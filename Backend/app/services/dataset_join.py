"""Explicit multi-dataset relationships and row counts for the join preview."""

from typing import Literal

import polars as pl
from pydantic import BaseModel, Field


MAX_JOIN_ROWS = 500_000


class JoinRelationship(BaseModel):
    left_file: int = Field(ge=0)
    left_key: str = Field(min_length=1)
    right_file: int = Field(ge=0)
    right_key: str = Field(min_length=1)
    how: Literal["inner", "left", "full"]


def join_related_datasets(
    sources: list[tuple[str, pl.DataFrame]],
    relationships: list[JoinRelationship],
) -> tuple[pl.DataFrame, dict]:
    """Join one new source per step while retaining every source column's identity."""
    if len(sources) < 2 or len(relationships) != len(sources) - 1:
        raise ValueError("Add one relationship for each dataset after the starting dataset.")

    base = relationships[0].left_file
    if base >= len(sources):
        raise ValueError("The starting dataset is missing.")
    result = sources[base][1]
    used = set(result.columns)
    columns_by_file = {base: {name: name for name in result.columns}}
    steps = []

    for relation in relationships:
        left, right = relation.left_file, relation.right_file
        if left not in columns_by_file or right >= len(sources) or right in columns_by_file:
            raise ValueError("Each relationship must link an included dataset to a new dataset.")
        left_name = sources[left][0]
        right_name, right_frame = sources[right]
        left_column = columns_by_file[left].get(relation.left_key)
        if left_column is None:
            raise ValueError(f"Join column '{relation.left_key}' is missing from '{left_name}'.")
        if relation.right_key not in right_frame.columns:
            raise ValueError(f"Join column '{relation.right_key}' is missing from '{right_name}'.")

        # Keep both source columns, including key columns from outer joins. A
        # later relationship must see nulls where its source had no matching row.
        renames = {}
        for column in right_frame.columns:
            alias, suffix = column, 2
            while alias in used:
                alias = f"{column}_{suffix}"
                suffix += 1
            renames[column] = alias
            used.add(alias)
        right_frame = right_frame.rename(renames)
        right_column = renames[relation.right_key]
        match_key = "__join_match"
        while match_key in used:
            match_key += "_"
        left_expr, right_expr = pl.col(left_column), pl.col(right_column)
        if result.schema[left_column] != right_frame.schema[right_column]:
            # Compare mixed dtypes without rewriting the source values or
            # sacrificing precision in numeric identifiers.
            left_expr, right_expr = left_expr.cast(pl.String), right_expr.cast(pl.String)
        left_frame = result.with_columns(left_expr.alias(match_key))
        right_frame = right_frame.with_columns(right_expr.alias(match_key))

        left_counts = left_frame.group_by(match_key).agg(pl.len().cast(pl.UInt64).alias("left_count"))
        right_counts = right_frame.group_by(match_key).agg(pl.len().cast(pl.UInt64).alias("right_count"))
        matched_left, matched_right, pairs = left_counts.join(right_counts, on=match_key).select(
            pl.col("left_count").sum(),
            pl.col("right_count").sum(),
            (pl.col("left_count") * pl.col("right_count")).sum().alias("pairs"),
        ).row(0)
        left_unmatched = left_frame.height - matched_left
        right_unmatched = right_frame.height - matched_right
        total = pairs
        if relation.how in {"left", "full"}:
            total += left_unmatched
        if relation.how == "full":
            total += right_unmatched
        if total > MAX_JOIN_ROWS:
            raise ValueError(f"Joining '{right_name}' would produce {total:,} rows, exceeding the {MAX_JOIN_ROWS:,}-row limit.")

        result = left_frame.join(right_frame, on=match_key, how=relation.how, coalesce=True).drop(match_key)
        columns_by_file[right] = renames
        steps.append({
            **relation.model_dump(),
            "left_rows": left_frame.height,
            "right_rows": right_frame.height,
            "left_unmatched": left_unmatched,
            "right_unmatched": right_unmatched,
            "matched_pairs": pairs,
            "extra_matches": pairs - matched_left,
            "output_rows": result.height,
        })

    return result, {
        "files": [{"filename": name, "rows": frame.height} for name, frame in sources],
        "steps": steps,
        "output_rows": result.height,
        "output_columns": result.width,
    }
