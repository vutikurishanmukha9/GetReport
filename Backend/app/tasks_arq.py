import os
import uuid
import gc
import json
import logging
import asyncio
from io import BytesIO
from typing import Dict, Any, Optional, List
from pathlib import Path

import polars as pl

from app.core.config import settings
from app.core.task_dispatcher import register_task
from app.core.auth import validate_task_id
from app.services.task_manager import title_task_manager, TaskStatus, JobWriteConflict, JobCommitUncertain
from app.services.storage import get_storage_provider
from app.services.rag_service import rag_service

# Domain Services
from app.services.data_processing import (
    load_dataframe,
    inspect_dataset,
    clean_data,
    get_dataset_info,
    ParseError,
    _to_snake_case,
)
from app.services.row_intelligence import _parse_numeric_text
from app.services.issue_ledger import IssueLedger, detect_issues, apply_remediation_with_audit
from app.services.transformation_dag import create_dag
from app.services.analysis import analyze_dataset, build_empty_dataset_analysis, EmptyDatasetError
from app.services.analysis_config import AnalysisConfig
from app.services.dataset_versioning import build_schema_profile, build_historical_comparison
from app.services.comparison import comparison_service
from app.services.row_comparison import RowComparison
from app.services.row_comparison_cache import cache_row_preview
from app.services.visualization import generate_charts
from app.services.llm_insight import generate_insights, generate_insights_sync
from app.services.report_generator import generate_pdf_report

logger = logging.getLogger(__name__)
storage = get_storage_provider()


# ─────────────────────────────────────────────────────────────────────────────
# Helper: RAG Narrative Builder
# ─────────────────────────────────────────────────────────────────────────────

def build_rag_narrative(filename: str, analysis: dict, cleaning: dict, insights_text: str, info: dict) -> str:
    """
    Convert structured analysis results into natural-language prose for RAG embedding.
    """
    sections: List[str] = []

    # 1. Dataset overview
    rows = info.get("rows", "N/A")
    columns = info.get("columns", [])
    col_count = len(columns) if isinstance(columns, list) else columns
    sections.append(
        f"This dataset '{filename}' contains {rows} rows and {col_count} columns. "
        f"The columns include: {', '.join(columns[:20]) if isinstance(columns, list) else 'N/A'}."
    )

    # 2. Summary statistics as prose
    summary = analysis.get("summary", {})
    if summary and isinstance(summary, dict):
        stat_lines = []
        for col, stats in list(summary.items())[:15]:
            if isinstance(stats, dict):
                parts = []
                if "mean" in stats:
                    parts.append(f"average of {stats['mean']}")
                if "min" in stats:
                    parts.append(f"minimum of {stats['min']}")
                if "max" in stats:
                    parts.append(f"maximum of {stats['max']}")
                if "std" in stats:
                    parts.append(f"standard deviation of {stats['std']}")
                if "null_count" in stats:
                    parts.append(f"{stats['null_count']} missing values")
                if parts:
                    stat_lines.append(f"The column '{col}' has {', '.join(parts)}.")
        if stat_lines:
            sections.append("Summary statistics for key columns:\n" + "\n".join(stat_lines))

    # 3. Correlations as prose
    strong_corrs = analysis.get("strong_correlations", [])
    if strong_corrs and isinstance(strong_corrs, list):
        corr_lines = []
        for c in strong_corrs[:10]:
            if isinstance(c, dict):
                col_a = c.get("column_a", c.get("col1", ""))
                col_b = c.get("column_b", c.get("col2", ""))
                r = c.get("r_value", c.get("correlation", 0))
                direction = c.get("direction", "positive" if r > 0 else "negative")
                strength = c.get("strength", "strong")
                corr_lines.append(
                    f"There is a {strength} {direction} correlation between "
                    f"'{col_a}' and '{col_b}' with correlation coefficient {r:.4f}. "
                    f"When {col_a.replace('_', ' ')} increases, "
                    f"{col_b.replace('_', ' ')} {'also increases' if direction == 'positive' else 'tends to decrease'}."
                )
        if corr_lines:
            sections.append("Key correlations and feature relationships:\n" + "\n".join(corr_lines))

    # 4. Outliers as prose
    outliers = analysis.get("outliers", {})
    if outliers and isinstance(outliers, dict):
        outlier_lines = []
        for col, details in list(outliers.items())[:10]:
            if isinstance(details, dict):
                cnt = details.get("count", 0)
                pct = details.get("percentage", 0)
                outlier_lines.append(
                    f"Column '{col}' has {cnt} outlier values ({pct:.1f}% of records), "
                    f"representing unusually high or low data points."
                )
        if outlier_lines:
            sections.append("Outlier and anomaly detection results:\n" + "\n".join(outlier_lines))

    # 5. Data quality and confidence
    confidence = analysis.get("confidence_scores", {})
    if confidence and isinstance(confidence, dict):
        quality_score = confidence.get(
            "dataset_confidence",
            confidence.get("dataset_overall", confidence.get("overall_score", "")),
        )
        grade = confidence.get("dataset_grade", confidence.get("grade", ""))
        if quality_score:
            sections.append(
                f"The overall data quality confidence score is {quality_score}% (grade: {grade}). "
                f"This reflects schema consistency, null rate, and data integrity checks."
            )

    # 6. AI-generated insights
    if insights_text:
        clean_text = (
            insights_text.replace("**", "")
            .replace("<b>", "")
            .replace("</b>", "")
            .replace("<i>", "")
            .replace("</i>", "")
        )
        sections.append(f"AI-generated strategic insights:\n{clean_text}")

    # 7. Data cleaning actions
    if cleaning and isinstance(cleaning, dict):
        cleaning_parts = []
        dup = cleaning.get("duplicate_rows_removed", 0)
        empty = cleaning.get("empty_rows_dropped", 0)
        num_fill = cleaning.get("numeric_nans_filled", 0)
        cat_fill = cleaning.get("categorical_nans_filled", 0)
        if dup:
            cleaning_parts.append(f"removed {dup} duplicate rows")
        if empty:
            cleaning_parts.append(f"dropped {empty} empty rows")
        if num_fill:
            cleaning_parts.append(f"imputed {num_fill} missing numeric values")
        if cat_fill:
            cleaning_parts.append(f"imputed {cat_fill} missing categorical values")
        if cleaning_parts:
            sections.append(f"Data cleaning actions performed: {', '.join(cleaning_parts)}.")
        else:
            sections.append(
                "Data cleaning: No significant cleaning actions were required. The dataset was already in good shape."
            )

    return "\n\n".join(sections)


# ─────────────────────────────────────────────────────────────────────────────
# Task 1: Inspect File (Phase 1)
# ─────────────────────────────────────────────────────────────────────────────

@register_task("app.tasks.inspect_file")
@register_task("inspect_file_task")
async def inspect_file_task(ctx: Optional[dict], task_id: str, file_ref: str, filename: str,
                            snowflake_meta: Optional[dict] = None):
    """
    Phase 1: Ingest Data -> Inspect Quality -> Detect Issues -> Wait for User Confirmation.
    """
    logger.info("Starting inspect_file_task for task_id=%s, filename=%s", task_id, filename)
    try:
        title_task_manager.update_progress(task_id, 10, "Loading file with Polars streaming engine...")

        file_path = storage.get_absolute_path(file_ref)
        if not os.path.exists(file_path):
            raise ParseError(f"Uploaded file not found on disk: {file_ref}")

        # 1. Load via Polars streaming engine
        try:
            df = await asyncio.to_thread(load_dataframe, file_path, preserve_values=True)
        except Exception as e:
            raise ParseError(f"Load failed: {e}")

        # Ensure file has parseable tabular structure
        if df.width == 0:
            logger.warning("Task %s: File '%s' has 0 columns; supplying fallback schema.", task_id, filename)
            df = pl.DataFrame({"blank_record": []})

        if df.height == 0:
            logger.info("Task %s: Uploaded file '%s' has %d columns but 0 rows.", task_id, filename, df.width)
        else:
            total_cells = df.height * df.width
            total_nulls = int(df.null_count().sum_horizontal()[0]) if df.width > 0 else 0
            if total_nulls >= total_cells:
                logger.info("Task %s: Uploaded file '%s' contains only empty/blank cells across all %d rows.", task_id, filename, df.height)

        # 2. Inspect data quality
        title_task_manager.update_progress(task_id, 25, "Inspecting data quality & schema...")
        quality_report = await asyncio.to_thread(inspect_dataset, df)

        # 3. Detect issues for Issue Ledger
        title_task_manager.update_progress(task_id, 35, "Detecting data quality issues...")
        issue_ledger = await asyncio.to_thread(detect_issues, df)
        issue_count = len(issue_ledger.issues)
        logger.info("Task %s: Detected %d data issues.", task_id, issue_count)

        # 4. Build partial result and pause for user input
        existing_job = await title_task_manager.get_job_async(task_id)
        existing_fk = existing_job.result.get("fk_integrity") if existing_job and isinstance(existing_job.result, dict) else None
        partial_result = {
            "filename": filename,
            "quality_report": quality_report,
            "issue_ledger": issue_ledger.to_dict(),
            "_file_ref": file_ref,
            "stage": "INSPECTION",
        }
        if snowflake_meta is not None:
            partial_result["snowflake_meta"] = snowflake_meta
        if existing_fk:
            partial_result["fk_integrity"] = existing_fk

        title_task_manager.update_status(task_id, TaskStatus.WAITING_FOR_USER, partial_result, expected_version=existing_job.version)
        title_task_manager.update_progress(task_id, 40, f"Review {issue_count} detected issues")

        del df
        gc.collect()

    except (JobWriteConflict, JobCommitUncertain):
        logger.warning("Worker could not commit its snapshot for task %s", task_id)
        raise
    except Exception as e:
        logger.error("Inspection failed for task %s: %s", task_id, e, exc_info=True)
        title_task_manager.fail_job(task_id, str(e))
        if file_ref:
            try:
                storage.delete(file_ref)
            except Exception:
                pass


# ─────────────────────────────────────────────────────────────────────────────
# Task 2: Resume Analysis Pipeline (Phase 2)
# ─────────────────────────────────────────────────────────────────────────────

@register_task("app.tasks.resume_analysis")
@register_task("resume_analysis_task")
async def resume_analysis_pipeline_task(
    ctx: Optional[dict],
    task_id: str,
    rules: Dict[str, Any],
    analysis_config_dict: Optional[Dict[str, Any]] = None,
):
    """
    Phase 2: Comprehensive pipeline executing:
      1. Data Cleaning
      2. Statistical Analysis
      3. Parallel Charts & AI Narrative Generation (via asyncio.gather)
      4. Report Compilation (Typst engine)
      5. Background RAG Vector Store Ingestion
    """
    logger.info("Starting resume_analysis_pipeline_task for task_id=%s", task_id)

    # 1. Load Job
    job = await title_task_manager.get_job_async(task_id)
    if not job or not job.result:
        logger.error("Task %s invalid for resumption: job or job.result missing.", task_id)
        title_task_manager.fail_job(task_id, "Job state invalid for resumption.")
        return

    file_ref = job.result.get("_file_ref") or job.result.get("_temp_path")
    filename = job.result.get("filename", "unknown")
    reviewed_ledger_data = job.result.get("issue_ledger")
    reviewed_ledger = (
        IssueLedger.from_dict(reviewed_ledger_data)
        if isinstance(reviewed_ledger_data, dict)
        else None
    )

    if not file_ref:
        title_task_manager.fail_job(task_id, "Source file reference missing.")
        return

    try:
        # Step 1: Clean Data
        if job.status == TaskStatus.WAITING_FOR_USER:
            await title_task_manager.update_status_async(
                task_id, TaskStatus.PROCESSING, expected_version=job.version,
            )
        title_task_manager.update_progress(task_id, 45, "Applying cleaning rules & transformations...")
        file_path = storage.get_absolute_path(file_ref)
        if not os.path.exists(file_path):
            raise ValueError(f"Source file missing from disk: {file_ref}")

        df = await asyncio.to_thread(load_dataframe, file_path, preserve_values=True)

        def _clean_and_compare_worker(df):
            effective_rules: Dict[str, Any] = dict(rules or {})
            remediation_audit: Dict[str, Any] = {}
            dag = create_dag(df, filename)
            row_comparison = RowComparison(df)
            pre_clean_df = df

            if reviewed_ledger and reviewed_ledger.issues:
                pre_clean_df, remediation_audit = apply_remediation_with_audit(
                    df, reviewed_ledger, dag=dag, row_comparison=row_comparison,
                )
                for col_name in remediation_audit.get("applied_columns", []):
                    if col_name:
                        effective_rules.setdefault(col_name, {"action": "skip"})
                for rej in remediation_audit.get("rejected", []):
                    if rej.get("issue_type") == "duplicates":
                        effective_rules.setdefault("skip_duplicates", True)
                    elif rej.get("column"):
                        effective_rules.setdefault(rej["column"], {"action": "skip"})

            cleaned_df, cleaning_report, transformation_dag = clean_data(
                pre_clean_df, effective_rules, dag, filename, row_comparison=row_comparison,
            )
            if remediation_audit:
                ledger_dups = int(remediation_audit.get("duplicates_removed", 0) or 0)
                if ledger_dups > 0:
                    cleaning_report.duplicate_rows_removed += ledger_dups
                    cleaning_report.finalize()
                cleaning_report.remediation_audit = remediation_audit

            comp_report = comparison_service.compare(
                df, cleaned_df, column_names=row_comparison.column_names,
                schema_verified=row_comparison.column_names is not None,
            )
            try:
                preview = row_comparison.build_preview(cleaned_df)
            except (pl.exceptions.PolarsError, TypeError, ValueError, OverflowError):
                logger.warning("Row comparison examples unavailable for task %s", task_id)
                preview = None
            return cleaned_df, cleaning_report, transformation_dag, comp_report, remediation_audit, preview

        cleaned_df, cleaning_report, transformation_dag, comparison_report, remediation_audit, row_preview = await asyncio.to_thread(
            _clean_and_compare_worker, df
        )
        del df
        gc.collect()

        if cleaned_df.width == 0:
            logger.info("Task %s: Cleaned dataset has 0 columns remaining. Proceeding with analysis.", task_id)

        if cleaned_df.height == 0:
            logger.info("Task %s: Cleaned dataset has 0 rows remaining. Proceeding with empty-dataset analysis.", task_id)

        # Persist intermediate cleaned data (Parquet)
        buffer = BytesIO()
        cleaned_df.write_parquet(buffer)
        buffer.seek(0)
        cleaned_file_ref = storage.save_upload(buffer, f"cleaned_{task_id}.parquet")

        # Zero-latency in-memory handoff directly to BI engine
        try:
            from app.services.superset_engine import superset_engine
            superset_engine.prewarm_dataset(
                task_id=task_id,
                file_ref=cleaned_file_ref,
                df=cleaned_df,
                file_path=storage.get_absolute_path(cleaned_file_ref)
            )
        except Exception as prewarm_err:
            logger.warning("Could not prewarm BI engine cache: %s", prewarm_err)

        # In-memory Superset Explore engine reads cleaned_file_ref directly with zero external latency
        if getattr(settings, "SUPERSET_EXTERNAL_COMPANION_ENABLED", False):
            from app.services.superset_service import superset_service
            try:
                await superset_service.sync_dataset_to_superset(task_id, cleaned_df)
            except Exception as sup_err:
                logger.warning(f"Non-blocking external Superset sync notice: {sup_err}")

        # Step 2: Statistical Analysis
        title_task_manager.update_progress(task_id, 60, "Running deep statistical analysis...")
        top_cats = rules.get("top_categories", 10)

        analysis_config = None
        if analysis_config_dict:
            try:
                analysis_config = AnalysisConfig(**analysis_config_dict)
            except Exception as conf_err:
                logger.warning("Could not parse analysis_config (%s). Using defaults.", conf_err)
                analysis_config = AnalysisConfig.default()
        else:
            analysis_config = AnalysisConfig.default()

        def _analysis_worker():
            # Keep source representations in the cleaned artifact. Analyze numeric
            # text only when every remaining non-null value parses unambiguously.
            measures = []
            for name in cleaning_report.row_triage.get("numeric_text_columns", []):
                if name in cleaned_df.columns and cleaned_df[name].dtype == pl.String:
                    values = _parse_numeric_text(cleaned_df[name])
                    if values.null_count() == cleaned_df[name].null_count():
                        measures.append(values.alias(name))
            analysis_df = cleaned_df.with_columns(measures) if measures else cleaned_df
            try:
                analysis_res = analyze_dataset(analysis_df, top_cats, analysis_config)
            except EmptyDatasetError:
                logger.info("Task %s: Empty dataset detected during analysis; building empty-dataset analysis profile.", task_id)
                analysis_res = build_empty_dataset_analysis(cleaned_df)
            ds_info = get_dataset_info(cleaned_df)
            iss_ledger = detect_issues(
                cleaned_df,
                smart_schema=analysis_res.get("smart_schema") if isinstance(analysis_res, dict) else None,
                outliers=analysis_res.get("outliers") if isinstance(analysis_res, dict) else None,
            )
            sch_profile = build_schema_profile(cleaned_df)
            prev_job = title_task_manager.find_previous_completed_job(
                task_id, filename, owner_id=getattr(job, "owner_id", None)
            )
            hist_comp = build_historical_comparison(
                prev_job.id if prev_job else None,
                prev_job.result if prev_job else None,
                sch_profile,
            )
            return analysis_res, ds_info, iss_ledger, sch_profile, hist_comp, analysis_df

        (
            analysis_result,
            dataset_info,
            issue_ledger,
            schema_profile,
            historical_comparison,
            analysis_df,
        ) = await asyncio.to_thread(_analysis_worker)

        if "snowflake_meta" in job.result:
            analysis_result["snowflake_meta"] = job.result["snowflake_meta"]
        config_snapshot = analysis_config.snapshot()

        # Propagate rejected issue decisions so residual scans preserve explicit rejections
        if reviewed_ledger and reviewed_ledger.issues and issue_ledger:
            rejected_lookup = {
                (iss.issue_type, _to_snake_case(iss.column) if iss.column else None): iss.user_note
                for iss in reviewed_ledger.issues
                if iss.status == "rejected"
            }
            for post_issue in issue_ledger.issues:
                key = (post_issue.issue_type, _to_snake_case(post_issue.column) if post_issue.column else None)
                if key in rejected_lookup:
                    post_issue.status = "rejected"
                    if rejected_lookup[key] and not post_issue.user_note:
                        post_issue.user_note = rejected_lookup[key]

        issue_ledger_dict = issue_ledger.to_dict() if hasattr(issue_ledger, "to_dict") else issue_ledger
        if isinstance(issue_ledger_dict, dict) and remediation_audit:
            issue_ledger_dict["remediation_audit"] = remediation_audit

        # Step 3: Parallel Execution of Visualizations & LLM Insights
        title_task_manager.update_progress(task_id, 75, "Generating charts and AI insights concurrently...")

        async def _run_charts():
            try:
                charts, _ = await asyncio.to_thread(generate_charts, analysis_df)
                return charts
            except Exception as c_err:
                logger.error("Charts generation error: %s", c_err, exc_info=True)
                return {}

        async def _run_insights():
            try:
                insights = await generate_insights(analysis_result)
                return insights.to_dict() if hasattr(insights, "to_dict") else dict(insights)
            except Exception as i_err:
                logger.error("Insights generation error: %s", i_err, exc_info=True)
                return {}

        charts_res, insights_res = await asyncio.gather(_run_charts(), _run_insights())

        # Step 4: Compile Report (Typst Native Vector Engine)
        title_task_manager.update_progress(task_id, 90, "Compiling PDF Report via Typst engine...")

        analysis_data = analysis_result.copy()
        if insights_res:
            analysis_data["insights"] = insights_res
        if cleaning_report:
            analysis_data["cleaning_report"] = cleaning_report.to_dict()
        if comparison_report:
            analysis_data["comparison_report"] = comparison_report.to_dict()
        if issue_ledger_dict:
            analysis_data["issue_ledger"] = issue_ledger_dict

        title_task_manager.update_progress(task_id, 95, "Rendering PDF...")

        def _compile_pdf():
            pdf_buf, _ = generate_pdf_report(
                analysis_data,
                charts_res,
                filename,
            )
            pdf_raw = pdf_buf.getvalue()
            import re as _re
            safe_fn = _re.sub(r"[^a-zA-Z0-9_.-]", "_", os.path.basename(str(filename or "report"))) or "report"
            out_dir = os.path.join(os.getcwd(), "outputs")
            os.makedirs(out_dir, exist_ok=True)
            out_name = f"{task_id}_{uuid.uuid4().hex}_{safe_fn}.pdf"
            out_path = os.path.join(out_dir, out_name)
            if not Path(out_path).resolve().is_relative_to(Path(out_dir).resolve()):
                raise ValueError(f"Unsafe PDF output path rejected: {out_name}")
            with open(out_path, "wb") as f_out:
                f_out.write(pdf_raw)
            report_file_ref = None
            try:
                report_file_ref = storage.save_upload(BytesIO(pdf_raw), out_name)
            except Exception as store_err:
                logger.warning("Could not persist PDF to StorageProvider for task %s: %s", task_id, store_err)
            return out_path, report_file_ref

        pdf_path, report_file_ref = await asyncio.to_thread(_compile_pdf)

        preview_reference = None
        if row_preview is not None:
            try:
                preview_reference = await cache_row_preview(task_id, row_preview, ctx.get("redis"))
            except Exception:
                logger.warning("Could not cache masked row examples for task %s", task_id)

        # Assemble final result
        final_result = {
            "filename": filename,
            "info": dataset_info,
            "cleaning_report": cleaning_report.to_dict() if hasattr(cleaning_report, "to_dict") else cleaning_report,
            "analysis": analysis_result,
            "charts": charts_res,
            "insights": insights_res,
            "transformation_dag": (
                transformation_dag.to_dict() if hasattr(transformation_dag, "to_dict") else transformation_dag
            ),
            "comparison_report": (
                comparison_report.to_dict() if hasattr(comparison_report, "to_dict") else comparison_report
            ),
            "comparison_preview_ref": preview_reference,
            "issue_ledger": issue_ledger_dict,
            "reviewed_issue_ledger": (
                reviewed_ledger.to_dict() if reviewed_ledger and reviewed_ledger.issues else None
            ),
            "analysis_config": config_snapshot,
            "schema_profile": schema_profile,
            "historical_comparison": historical_comparison,
            "cleaned_file_ref": cleaned_file_ref,
            "report_path": pdf_path,
            "report_file_ref": report_file_ref,
        }

        # Propagate PII & data_quality from analysis into top-level job result for graph/API visibility
        if isinstance(analysis_result, dict):
            if analysis_result.get("pii"):
                final_result["pii"] = analysis_result["pii"]
            if analysis_result.get("data_quality"):
                final_result["data_quality"] = analysis_result["data_quality"]
        existing_fk = job.result.get("fk_integrity") if isinstance(job.result, dict) else None
        if existing_fk:
            final_result["fk_integrity"] = existing_fk
        # Mark job complete
        title_task_manager.complete_job(task_id, final_result, report_path=pdf_path, source_job=job)
        logger.info("Successfully completed analysis pipeline for task %s (PDF: %s)", task_id, pdf_path)

        try:
            raw_insights_text = ""
            if isinstance(insights_res, dict):
                raw_insights_text = insights_res.get("insights_text", "")
            rag_narrative = build_rag_narrative(
                filename,
                analysis_result,
                final_result["cleaning_report"],
                raw_insights_text,
                dataset_info,
            )
            # Schedule non-blocking RAG ingestion
            asyncio.create_task(rag_ingest_task(ctx, task_id, rag_narrative))
        except Exception as rag_err:
            logger.warning("Could not initiate RAG narrative generation: %s", rag_err)

        # Pre-compute BI studio schema & default ECharts option in background so BI Studio is instantaneous
        try:
            from app.services.superset_engine import superset_engine
            asyncio.create_task(asyncio.to_thread(superset_engine.introspect_dataset, task_id))
        except Exception as bi_pre_err:
            logger.debug("Non-blocking background BI introspection notice: %s", bi_pre_err)

        # Cleanup source file
        try:
            storage.delete(file_ref)
        except Exception:
            pass

        gc.collect()
        return final_result

    except (JobWriteConflict, JobCommitUncertain):
        logger.warning("Worker could not commit its snapshot for task %s", task_id)
        raise
    except Exception as e:
        logger.error("Analysis pipeline failed for task %s: %s", task_id, e, exc_info=True)
        title_task_manager.fail_job(task_id, f"Analysis pipeline failed: {str(e)}")
        raise


# ─────────────────────────────────────────────────────────────────────────────
# Task 3: Standalone / Re-generation PDF Task
# ─────────────────────────────────────────────────────────────────────────────

@register_task("app.tasks.generate_pdf")
@register_task("generate_pdf_task")
async def generate_pdf_task(ctx: Optional[dict], task_id: str):
    """
    Generate PDF for download (Standalone / Re-generation).
    """
    logger.info("Starting generate_pdf_task for task_id=%s", task_id)
    job = await title_task_manager.get_job_async(task_id)
    if not job or not job.result:
        logger.error("Job %s not ready for PDF generation.", task_id)
        return

    try:
        result = job.result
        output_dir = os.path.join(os.getcwd(), "outputs")
        os.makedirs(output_dir, exist_ok=True)

        filename = result.get("filename", "unknown")
        import re as _re
        safe_fn = _re.sub(r"[^a-zA-Z0-9_.-]", "_", os.path.basename(str(filename or "report"))) or "report"
        pdf_name = f"{task_id}_{uuid.uuid4().hex}_{safe_fn}.pdf"
        pdf_path = os.path.join(output_dir, pdf_name)
        if not Path(pdf_path).resolve().is_relative_to(Path(output_dir).resolve()):
            raise ValueError(f"Unsafe PDF output path rejected: {pdf_name}")

        analysis_data = result.get("analysis", {}).copy()
        insights_data = result.get("insights", {})
        if insights_data:
            analysis_data["insights"] = insights_data

        cleaning_data = result.get("cleaning_report", {})
        if cleaning_data:
            analysis_data["cleaning_report"] = cleaning_data
        if result.get("comparison_report"):
            analysis_data["comparison_report"] = result["comparison_report"]
        if result.get("issue_ledger"):
            analysis_data["issue_ledger"] = result["issue_ledger"]

        def _render():
            pdf_buffer, _ = generate_pdf_report(
                analysis_data,
                result.get("charts", {}),
                filename,
            )
            pdf_raw = pdf_buffer.getvalue()
            with open(pdf_path, "wb") as f:
                f.write(pdf_raw)
            try:
                return storage.save_upload(BytesIO(pdf_raw), pdf_name)
            except Exception as store_err:
                logger.warning("Could not persist PDF to StorageProvider for task %s: %s", task_id, store_err)
                return None

        report_file_ref = await asyncio.to_thread(_render)
        if report_file_ref and isinstance(job.result, dict):
            job.result["report_file_ref"] = report_file_ref
        title_task_manager.complete_job(task_id, job.result, report_path=pdf_path, source_job=job)
        logger.info("generate_pdf_task successfully finished for %s at %s", task_id, pdf_path)

    except (JobWriteConflict, JobCommitUncertain):
        logger.warning("Worker could not commit its snapshot for task %s", task_id)
        raise
    except Exception as e:
        logger.error("PDF Gen Task Failed for task %s: %s", task_id, e, exc_info=True)
        title_task_manager.set_report_status(task_id, "failed")


# ─────────────────────────────────────────────────────────────────────────────
# Task 4: RAG Ingest Task
# ─────────────────────────────────────────────────────────────────────────────

@register_task("app.tasks.rag_ingest")
@register_task("rag_ingest_task")
async def rag_ingest_task(ctx: Optional[dict], task_id: str, text: str):
    """
    Ingest text into vector store (RAG) and construct Dataset Knowledge Graph.
    """
    logger.info("Starting rag_ingest_task for task_id=%s (text length: %d chars)", task_id, len(text))
    try:
        job = await title_task_manager.get_job_async(task_id)
        ingest_res = await asyncio.to_thread(rag_service.ingest_report_blocking, task_id, text)
        vector_file_ref = ingest_res.get("vector_file_ref") if isinstance(ingest_res, dict) else None

        # Wire TableSemanticChunker for structured profiling entity chunks
        if job and job.result:
            try:
                from app.core.rag_utils import TableSemanticChunker
                from app.services.report_normalizer import extract_ledger_issues
                chunker = TableSemanticChunker()
                ledger_issues = extract_ledger_issues(job.result)
                structured_chunks = chunker.chunk_dataset_profile(job.result, ledger_issues)
                if structured_chunks:
                    combined_structured = "\n\n".join(c["content"] for c in structured_chunks)
                    chunk_ingest_res = await asyncio.to_thread(
                        rag_service.ingest_report_blocking,
                        task_id,
                        combined_structured,
                        {"source": "semantic_profile"}
                    )
                    if isinstance(chunk_ingest_res, dict) and chunk_ingest_res.get("vector_file_ref"):
                        vector_file_ref = chunk_ingest_res["vector_file_ref"]
                    logger.info("Indexed %d structured profile entity chunks for task %s", len(structured_chunks), task_id)
            except Exception as chunk_err:
                logger.warning("Could not index semantic profile chunks: %s", chunk_err)

        def _graph_worker():
            if job and job.result and not job.result.get("graph_file_ref"):
                from app.services.dataset_graph_builder import build_dataset_graph
                from app.services.report_normalizer import extract_ledger_issues
                graph = build_dataset_graph(task_id, job.result, extract_ledger_issues(job.result))
                return storage.save_upload(BytesIO(graph.to_json().encode("utf-8")), f"{task_id}_graph.json")
            return None

        graph_file_ref = await asyncio.to_thread(_graph_worker)
        if job and isinstance(job.result, dict) and (graph_file_ref or vector_file_ref):
            updated = dict(job.result)
            if graph_file_ref:
                updated["graph_file_ref"] = graph_file_ref
            if vector_file_ref:
                updated["vector_file_ref"] = vector_file_ref
            await title_task_manager.update_result_async(task_id, updated, expected_version=job.version)

    except Exception as e:
        logger.error("RAG Ingestion Task failed for task %s: %s", task_id, e, exc_info=True)


# ─────────────────────────────────────────────────────────────────────────────
# Task 5: Asynchronous Snowflake Data Extraction
# ─────────────────────────────────────────────────────────────────────────────

@register_task("app.tasks.import_snowflake")
@register_task("import_snowflake_task")
async def import_snowflake_task(
    ctx: Optional[dict],
    user_id: str,
    session_id: str,
    task_id: str,
    query: str,
    output_path: str,
    byte_limit: int = 150 * 1024 * 1024,
):
    """
    Asynchronously streams Snowflake query results into local Parquet,
    profiles dataset out-of-core with DuckDB, and transitions to inspection review.
    """
    logger.info("Starting import_snowflake_task for task_id=%s", task_id)
    validate_task_id(task_id)

    from app.services.snowflake.vault import get_snowflake_vault
    from app.services.snowflake.driver import get_snowflake_driver
    from app.services.snowflake.executor import QueryCancelledException, execute_and_stream_snowflake
    from app.services.snowflake.profiler import profile_parquet_out_of_core
    from app.services.snowflake.query_guard import uses_table_sampling
    from app.services.snowflake.error_mapper import sanitize_snowflake_error
    from app.services.snowflake import state

    imported = await asyncio.to_thread(state.get_import, task_id)
    job = await title_task_manager.get_job_status_async(task_id)
    if not job or (imported and imported["phase"] in {"completed", "cancelled", "failed"}):
        return
    if job["status"] == TaskStatus.WAITING_FOR_USER:
        await asyncio.to_thread(state.set_import_phase, task_id, "completed")
        return

    def _cancel_requested() -> bool:
        current = state.get_import(task_id)
        return bool(current and current["cancel_requested"])

    def _record_phase(phase, query_id):
        state.set_import_phase(task_id, phase, query_id)
        if phase == "downloading":
            title_task_manager.update_progress(task_id, 25, "Downloading Snowflake results...")

    vault = get_snowflake_vault()

    try:
        if imported and imported["cancel_requested"] and not imported["query_id"]:
            raise QueryCancelledException("Snowflake import cancelled before submission.")
        creds = await asyncio.to_thread(vault.retrieve_session, user_id, session_id, False)
        if not creds:
            await asyncio.to_thread(state.set_import_phase, task_id, "failed")
            await title_task_manager.fail_job_async(
                task_id, "Snowflake session expired before extraction started. Reconnect and retry."
            )
            return
        title_task_manager.update_progress(task_id, 15, "Executing Snowflake query and streaming batches...")
        driver = get_snowflake_driver(use_mock=bool(creds.get("use_mock")))

        extract_summary = await asyncio.to_thread(
            execute_and_stream_snowflake,
            driver=driver,
            session_config=creds,
            query=query,
            output_path=output_path,
            task_id=task_id,
            byte_limit=min(byte_limit, settings.SNOWFLAKE_MAX_EXTRACT_MB * 1024 * 1024),
            vault=vault,
            resume_query_id=imported["query_id"] if imported else None,
            on_phase=_record_phase if imported else None,
            cancel_requested=_cancel_requested if imported else None,
        )

        if imported and not await asyncio.to_thread(state.set_import_phase, task_id, "finalizing"):
            raise QueryCancelledException("Snowflake result download cancelled.")
        title_task_manager.update_progress(task_id, 35, "Extract complete. Running out-of-core DuckDB profiling...")
        profile = await asyncio.to_thread(profile_parquet_out_of_core, output_path)

        filename = os.path.basename(output_path)

        def _persist_snowflake_parquet() -> str:
            with open(output_path, "rb") as pq_stream:
                ref = storage.save_upload(pq_stream, filename)
            try:
                resolved = storage.get_absolute_path(ref)
                if os.path.abspath(output_path) != os.path.abspath(resolved) and os.path.exists(output_path):
                    os.remove(output_path)
            except Exception as cleanup_err:
                logger.debug("Could not remove staging Snowflake parquet %s: %s", output_path, cleanup_err)
            return ref

        file_ref = await asyncio.to_thread(_persist_snowflake_parquet)

        # Transition into inspection pipeline for data health scoring & review gate
        await inspect_file_task(ctx, task_id, file_ref, filename, snowflake_meta={
            "query_id": extract_summary.get("query_id"),
            "total_rows": extract_summary.get("total_rows"),
            "total_bytes": extract_summary.get("total_bytes"),
            "truncated": extract_summary.get("truncated", False),
            "sampled": uses_table_sampling(query),
            "profile": profile,
        })
        inspected = await title_task_manager.get_job_status_async(task_id)
        await asyncio.to_thread(
            state.set_import_phase, task_id,
            "completed" if inspected and inspected["status"] == TaskStatus.WAITING_FOR_USER else "failed",
        )

    except (JobWriteConflict, JobCommitUncertain):
        logger.warning("Worker could not commit its snapshot for task %s", task_id)
        raise
    except QueryCancelledException:
        await asyncio.to_thread(state.set_import_phase, task_id, "cancelled")
        await title_task_manager.fail_job_async(task_id, "Snowflake import cancelled.")
    except Exception as e:
        logger.error("Snowflake ingestion failed for task %s (%s).", task_id, type(e).__name__)
        await asyncio.to_thread(state.set_import_phase, task_id, "failed")
        await title_task_manager.fail_job_async(task_id, sanitize_snowflake_error(e))
    finally:
        if os.path.exists(output_path):
            try:
                os.remove(output_path)
            except Exception:
                pass


# ─────────────────────────────────────────────────────────────────────────────
# ARQ Worker Settings (For Production Deployment: arq app.tasks_arq.WorkerSettings)
# ─────────────────────────────────────────────────────────────────────────────

try:
    from arq.connections import RedisSettings
    from arq.worker import func

    class WorkerSettings:
        functions = [
            func(inspect_file_task, name="app.tasks.inspect_file"),
            func(inspect_file_task, name="inspect_file_task"),
            func(resume_analysis_pipeline_task, name="app.tasks.resume_analysis"),
            func(resume_analysis_pipeline_task, name="resume_analysis_task"),
            func(generate_pdf_task, name="app.tasks.generate_pdf"),
            func(generate_pdf_task, name="generate_pdf_task"),
            func(rag_ingest_task, name="app.tasks.rag_ingest"),
            func(rag_ingest_task, name="rag_ingest_task"),
            func(import_snowflake_task, name="app.tasks.import_snowflake"),
            func(import_snowflake_task, name="import_snowflake_task"),
        ]
        _redis_url = settings.REDIS_URL or "redis://localhost:6379/0"
        try:
            redis_settings = RedisSettings.from_dsn(_redis_url)
            redis_settings.conn_timeout = 10
            redis_settings.conn_retries = 10
            redis_settings.conn_retry_delay = 2
        except Exception:
            redis_settings = RedisSettings()

        max_jobs = 8
        job_timeout = 600
        keep_result = 3600

except ImportError:
    WorkerSettings = None  # type: ignore
