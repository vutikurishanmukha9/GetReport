from typing import Tuple, List, Dict, Any, Optional
import numpy as np
import polars as pl
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, RobustScaler
from sklearn.impute import SimpleImputer

from .schemas import TaskType

ID_PATTERNS = ["id", "uuid", "guid", "key", "index", "hash", "row_num"]

class AutoMLMatrixPreprocessor:
    """
    Handles feature-target matrix preparation, anti-leakage filtering,
    categorical encoding, missing value imputation, and train/test splitting.
    """

    def __init__(self, random_state: int = 42):
        self.random_state = random_state

    def prepare_and_split(
        self,
        df: pl.DataFrame,
        target_col: str,
        task_type: TaskType,
        test_size: float = 0.2
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str], Dict[str, Any]]:
        """
        Prepares X_train, X_test, y_train, y_test, feature_names, and metadata.
        Raises ValueError if data is insufficient after cleaning.
        """
        # 1. Filter out rows where target is null
        valid_df = df.filter(pl.col(target_col).is_not_null())
        if len(valid_df) < 15:
            raise ValueError(f"Insufficient non-null rows for target '{target_col}' (found {len(valid_df)}).")

        # Subsample large datasets for memory efficiency and sub-second performance
        if len(valid_df) > 1500:
            valid_df = valid_df.sample(n=1500, seed=self.random_state)

        # 2. Extract and encode target
        y_raw = valid_df[target_col].to_numpy()
        meta: Dict[str, Any] = {"target_classes": None}

        if task_type in (TaskType.BINARY_CLASSIFICATION, TaskType.MULTICLASS_CLASSIFICATION):
            le = LabelEncoder()
            y = le.fit_transform(y_raw)
            meta["target_classes"] = [str(c) for c in le.classes_]
            # Ensure at least 2 distinct classes exist in target
            if len(np.unique(y)) < 2:
                raise ValueError("Target contains fewer than 2 distinct classes.")
        elif task_type == TaskType.REGRESSION:
            y = y_raw.astype(np.float64)
            # Filter non-finite targets if any
            finite_mask = np.isfinite(y)
            if np.sum(finite_mask) < 15:
                raise ValueError("Insufficient finite values for regression target.")
            if not np.all(finite_mask):
                valid_df = valid_df.filter(pl.Series(finite_mask))
                y = y[finite_mask]
        else:
            raise ValueError(f"Unsupported task type: {task_type}")

        # 3. Select and filter candidate features
        candidate_cols: List[str] = []
        for col in valid_df.columns:
            if col == target_col:
                continue
            col_lower = col.lower().strip()
            # Drop ID tokens
            if any(id_token == col_lower or f"_{id_token}" in col_lower or f"{id_token}_" in col_lower for id_token in ID_PATTERNS):
                continue
            # Drop date/time types
            dtype = valid_df[col].dtype
            if dtype in (pl.Date, pl.Datetime, pl.Time, pl.Duration):
                continue
            candidate_cols.append(col)

        if not candidate_cols:
            raise ValueError("No valid predictive features remaining after filtering ID/timestamp columns.")

        # 4. Split row indices BEFORE fitting imputers, ordinal maps, and scaler (zero train/test leakage)
        stratify = None
        if task_type in (TaskType.BINARY_CLASSIFICATION, TaskType.MULTICLASS_CLASSIFICATION):
            _, counts = np.unique(y, return_counts=True)
            if np.min(counts) >= 2:
                stratify = y

        indices = np.arange(len(valid_df))
        train_idx, test_idx, y_train, y_test = train_test_split(
            indices,
            y,
            test_size=test_size,
            random_state=self.random_state,
            stratify=stratify,
        )
        train_df = valid_df[train_idx]
        test_df = valid_df[test_idx]

        # 5. Process features using statistics derived strictly from training fold
        train_arrays: List[np.ndarray] = []
        test_arrays: List[np.ndarray] = []
        final_feature_names: List[str] = []
        numeric_medians: Dict[str, float] = {}
        categorical_maps: Dict[str, Dict[Any, int]] = {}

        for col in candidate_cols:
            train_series = train_df[col]
            test_series = test_df[col]
            dtype = train_series.dtype

            # Numeric handling
            if dtype in (
                pl.Int8, pl.Int16, pl.Int32, pl.Int64,
                pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64,
                pl.Float32, pl.Float64
            ):
                tr_arr = train_series.to_numpy().astype(np.float64)
                tr_valid_mask = np.isfinite(tr_arr) & (np.abs(tr_arr) <= 1e12)
                tr_valid_vals = tr_arr[tr_valid_mask]
                with np.errstate(all="ignore"):
                    if len(tr_valid_vals) == 0 or np.std(tr_valid_vals) < 1e-7:
                        continue

                    # Leakage check on training fold only
                    if task_type == TaskType.REGRESSION and len(tr_valid_vals) == len(tr_arr):
                        std_arr = np.std(tr_arr)
                        std_y = np.std(y_train)
                        if std_arr > 1e-7 and std_y > 1e-7:
                            corr = np.corrcoef(tr_arr, y_train)[0, 1]
                            if np.abs(corr) > 0.99:
                                continue  # Potential leakage or duplicate

                # Fit median strictly on training partition
                median_val = float(np.median(tr_valid_vals)) if len(tr_valid_vals) > 0 else 0.0
                numeric_medians[col] = median_val

                tr_arr = np.where(~tr_valid_mask, median_val, tr_arr)
                tr_arr = np.clip(tr_arr, -1e9, 1e9).astype(np.float32)

                te_arr = test_series.to_numpy().astype(np.float64)
                te_valid_mask = np.isfinite(te_arr) & (np.abs(te_arr) <= 1e12)
                te_arr = np.where(~te_valid_mask, median_val, te_arr)
                te_arr = np.clip(te_arr, -1e9, 1e9).astype(np.float32)

                train_arrays.append(tr_arr.reshape(-1, 1))
                test_arrays.append(te_arr.reshape(-1, 1))
                final_feature_names.append(col)

            # Categorical handling
            elif dtype in (pl.Utf8, pl.Categorical, pl.Boolean):
                n_unique = train_series.drop_nulls().n_unique()
                # Ignore very high cardinality strings (like descriptions, URLs, names)
                if n_unique < 2 or n_unique > 30:
                    continue

                # Fit ordinal map on training fold only
                val_counts = train_series.value_counts()
                top_vals = [row[0] for row in val_counts.rows() if row[0] is not None][:30]
                val_map = {val: idx + 1 for idx, val in enumerate(top_vals)}
                categorical_maps[col] = {val if isinstance(val, (str, bool, int)) else str(val): idx for val, idx in val_map.items()}

                tr_encoded = np.array([val_map.get(v, 0) for v in train_series.to_list()], dtype=np.float64)
                te_encoded = np.array([val_map.get(v, 0) for v in test_series.to_list()], dtype=np.float64)
                train_arrays.append(tr_encoded.reshape(-1, 1))
                test_arrays.append(te_encoded.reshape(-1, 1))
                final_feature_names.append(col)

        if not train_arrays:
            raise ValueError("No predictive features with sufficient variance remaining.")

        X_train_raw = np.hstack(train_arrays).astype(np.float32)
        X_train_raw = np.clip(np.nan_to_num(X_train_raw, nan=0.0, posinf=1e6, neginf=-1e6), -1e9, 1e9)
        X_test_raw = np.hstack(test_arrays).astype(np.float32)
        X_test_raw = np.clip(np.nan_to_num(X_test_raw, nan=0.0, posinf=1e6, neginf=-1e6), -1e9, 1e9)

        # 6. Robust scaling fitted strictly on training split and persisted for inference parity
        scaler = RobustScaler()
        X_train = np.nan_to_num(scaler.fit_transform(X_train_raw).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        X_test = np.nan_to_num(scaler.transform(X_test_raw).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

        meta["preprocessor_meta"] = {
            "version": 1,
            "feature_names": final_feature_names,
            "numeric_medians": numeric_medians,
            "categorical_maps": categorical_maps,
            "scaler_center": scaler.center_.tolist(),
            "scaler_scale": scaler.scale_.tolist(),
        }

        return X_train, X_test, y_train, y_test, final_feature_names, meta
