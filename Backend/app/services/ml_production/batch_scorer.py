from typing import Tuple, Dict, Any, List
import numpy as np
import polars as pl

from .schemas import ModelArtifactMetadata, BatchPredictionResult

class BatchInferenceEngine:
    """
    Performs high-throughput schema validation and vectorized batch prediction
    on unseen tabular datasets using saved production model artifacts.
    """

    def score_dataframe(
        self,
        model: Any,
        metadata: ModelArtifactMetadata,
        df: pl.DataFrame,
        preprocessor_meta: Dict[str, Any]
    ) -> Tuple[pl.DataFrame, BatchPredictionResult]:
        if df is None or len(df) == 0:
            return df, BatchPredictionResult(
                success=False,
                total_rows_scored=0,
                predictions_col="",
                error_message="Input dataset is empty."
            )

        # 1. Validate required feature columns
        missing_cols = [col for col in metadata.feature_names if col not in df.columns]
        if missing_cols:
            return df, BatchPredictionResult(
                success=False,
                total_rows_scored=0,
                predictions_col="",
                error_message=f"Missing {len(missing_cols)} required feature columns: {missing_cols[:5]}"
            )

        # 2. Extract feature matrix with saved training preprocessor parity when available
        meta_dict = preprocessor_meta if isinstance(preprocessor_meta, dict) else {}
        numeric_medians = meta_dict.get("numeric_medians") or {}
        categorical_maps = meta_dict.get("categorical_maps") or {}
        scaler_center = meta_dict.get("scaler_center")
        scaler_scale = meta_dict.get("scaler_scale")
        def incompatible(reason: str):
            return df, BatchPredictionResult(success=False, total_rows_scored=0,
                                             predictions_col="", error_message=reason)

        if not metadata.feature_names or meta_dict.get("feature_names", metadata.feature_names) != metadata.feature_names:
            return incompatible("Preprocessing feature order does not match the model.")
        if meta_dict.get("version", 1) != 1:
            return incompatible("Unsupported preprocessing version.")
        if not isinstance(numeric_medians, dict) or not isinstance(categorical_maps, dict):
            return incompatible("Invalid saved feature mappings.")
        has_scaler = scaler_center is not None or scaler_scale is not None
        if has_scaler and not all(
            isinstance(values, (list, tuple)) and len(values) == len(metadata.feature_names)
            for values in (scaler_center, scaler_scale)
        ):
            return incompatible("Invalid saved scaler dimensions.")

        arrays = []
        for col in metadata.feature_names:
            series = df[col]
            if col in categorical_maps:
                mapping = categorical_maps[col]
                if not isinstance(mapping, dict):
                    return incompatible(f"Invalid category mapping for {col}.")
                encoded = [mapping.get(v, mapping.get(str(v), 0)) if v is not None else 0
                           for v in series.cast(pl.String, strict=False).to_list()]
                # Keep original key types for artifacts saved by joblib.
                if series.dtype != pl.String:
                    encoded = [mapping.get(v, code) if isinstance(v, (bool, str, int, float)) else code
                               for v, code in zip(series.to_list(), encoded)]
                arrays.append(np.asarray(encoded, dtype=np.float64))
            elif col in numeric_medians or (not meta_dict and series.dtype.is_numeric()):
                arr = series.cast(pl.Float64, strict=False).to_numpy()
                if col in numeric_medians:
                    valid = np.isfinite(arr) & (np.abs(arr) <= 1e12)
                    arr = np.clip(np.where(valid, arr, numeric_medians[col]), -1e9, 1e9)
                else:
                    arr = np.where(np.isnan(arr), 0.0, arr)
                arrays.append(arr)
            else:
                return incompatible(f"No saved preprocessing rule for {col}.")
        X = np.column_stack(arrays)
        if has_scaler:
            center = np.asarray(scaler_center, dtype=np.float32)
            scale = np.asarray(scaler_scale, dtype=np.float32)
            if not np.isfinite(center).all() or not np.isfinite(scale).all() or (scale == 0).any():
                return incompatible("Invalid saved scaler values.")
            X = (X.astype(np.float32) - center) / scale

        # 3. Predict
        try:
            preds = model.predict(X)
        except Exception as e:
            return df, BatchPredictionResult(
                success=False,
                total_rows_scored=0,
                predictions_col="",
                error_message=f"Model prediction failed: {str(e)}"
            )

        pred_col_name = f"predicted_{metadata.target_column or 'target'}"
        enriched_df = df.with_columns(pl.Series(name=pred_col_name, values=preds))
        prob_col_name = None

        # Predict probabilities if binary classification
        if metadata.task_type == "binary_classification" and hasattr(model, "predict_proba"):
            try:
                probs = model.predict_proba(X)
                if probs.shape[1] >= 2:
                    prob_col_name = f"{pred_col_name}_probability"
                    enriched_df = enriched_df.with_columns(
                        pl.Series(name=prob_col_name, values=probs[:, 1])
                    )
            except Exception:
                pass

        return enriched_df, BatchPredictionResult(
            success=True,
            total_rows_scored=len(df),
            predictions_col=pred_col_name,
            probabilities_col=prob_col_name
        )
