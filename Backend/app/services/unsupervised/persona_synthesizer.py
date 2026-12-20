"""
Contrastive Persona Profile Synthesizer
=======================================
Translates numerical cluster centroids into human-readable business personas
by contrasting cluster averages against the population baseline.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np
import polars as pl

from .schemas import ClusterFeatureDiff, ClusterPersona


class PersonaSynthesizer:
    """
    Synthesizes actionable segment profiles from cluster memberships.
    """

    @classmethod
    def synthesize(
        cls,
        df: pl.DataFrame,
        labels: np.ndarray,
        k: int,
        numeric_cols: List[str],
        total_population: Optional[int] = None,
    ) -> List[ClusterPersona]:
        """
        Contrasts cluster means against population baseline and generates summaries.
        """
        sample_rows = df.height
        pop_rows = total_population if total_population and total_population > 0 else sample_rows
        personas: List[ClusterPersona] = []

        # Population averages (finite & realistic bounds to avoid sentinel distortion)
        pop_means: Dict[str, float] = {}
        for col in numeric_cols:
            s_num = df[col].cast(pl.Float64, strict=False)
            s_fin = s_num.filter(s_num.is_finite() & (s_num.abs() < 1e12))
            m = s_fin.mean()
            pop_means[col] = float(m) if m is not None and not math.isnan(m) else 0.0

        raw_segments: List[dict] = []
        for c in range(k):
            c_mask = labels == c
            c_sample_size = int(c_mask.sum())
            if c_sample_size == 0:
                continue

            share_pct = (c_sample_size / sample_rows) * 100.0
            c_size = int(round((share_pct / 100.0) * pop_rows))
            sub_df = df.filter(pl.Series(c_mask))

            diffs: List[ClusterFeatureDiff] = []
            for col in numeric_cols:
                pop_m = pop_means.get(col, 0.0)
                sub_num = sub_df[col].cast(pl.Float64, strict=False)
                sub_fin = sub_num.filter(sub_num.is_finite() & (sub_num.abs() < 1e12))
                sub_m = sub_fin.mean()
                c_m = float(sub_m) if sub_m is not None and not math.isnan(sub_m) else 0.0

                if abs(pop_m) > 1e-4:
                    index_ratio = c_m / pop_m
                else:
                    index_ratio = 1.0

                direction = "higher" if index_ratio >= 1.05 else ("lower" if index_ratio <= 0.95 else "average")
                if direction != "average":
                    diffs.append(
                        ClusterFeatureDiff(
                            feature=col,
                            cluster_mean=c_m,
                            population_mean=pop_m,
                            index_ratio=index_ratio,
                            direction=direction,
                        )
                    )

            # Sort by deviation from 1.0 (highest over/under indexation)
            diffs.sort(key=lambda d: -abs(d.index_ratio - 1.0))
            top_diffs = diffs[:4]
            raw_segments.append({
                "c_size": c_size,
                "share_pct": share_pct,
                "top_diffs": top_diffs,
            })

        # Order segments from largest population cohort to smallest so Cluster 1 is always primary
        raw_segments.sort(key=lambda seg: -seg["c_size"])

        for idx, seg in enumerate(raw_segments):
            c_size = seg["c_size"]
            share_pct = seg["share_pct"]
            top_diffs = seg["top_diffs"]

            if top_diffs:
                lead = top_diffs[0]
                sign = f"{lead.index_ratio:.1f}x higher" if lead.direction == "higher" else f"{abs(1.0 - lead.index_ratio) * 100:.0f}% lower"
                col_clean = lead.feature.replace("_", " ").title()
                name = f"Cluster {idx + 1}: {col_clean} ({sign})"

                summary_parts = [
                    f"{d.feature.replace('_', ' ').title()} is {d.index_ratio:.1f}x {d.direction} than average"
                    for d in top_diffs[:2]
                ]
                summary = f"Represents {share_pct:.1f}% of data ({c_size:,} records). Key pattern: " + "; ".join(summary_parts) + "."
            else:
                name = f"Cluster {idx + 1}: Balanced Segment"
                summary = f"Represents {share_pct:.1f}% of data ({c_size:,} records) with near-average distribution across all metrics."

            personas.append(
                ClusterPersona(
                    cluster_id=idx,
                    name=name,
                    size=c_size,
                    share_pct=share_pct,
                    distinguishing_features=top_diffs,
                    summary=summary,
                )
            )

        return personas
