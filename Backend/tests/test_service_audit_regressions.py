import threading
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from app.services.dataset_versioning import calculate_population_stability_index as psi
from app.services.ml_production.batch_scorer import BatchInferenceEngine
from app.services.ml_production.schemas import ModelArtifactMetadata
from app.services.snowflake import profiler


def test_extract_profile_names_and_chunks(tmp_path):
    path = tmp_path / "owner's extract.parquet"
    names = ["Order Amount", 'A"B', "select", "Revenue", "revenue"] + [f"col {i}" for i in range(20)]
    frame = pl.DataFrame({name: [None, i] for i, name in enumerate(names)})
    frame.write_parquet(path)
    profile = profiler.profile_parquet_out_of_core(path)
    assert profile["profile_status"] == "complete"
    assert list(profile["columns"]) == names
    assert all(c["null_percentage"] == 50 for c in profile["columns"].values())
    frame.clear().write_parquet(path)
    assert profiler.profile_parquet_out_of_core(path)["columns"]["select"]["null_count"] == 0


def test_profile_failure_preserves_first_chunk(tmp_path, monkeypatch):
    path = tmp_path / "partial.parquet"
    pl.DataFrame({f"x{i}": [1] for i in range(21)}).write_parquet(path)
    real = profiler.duckdb.connect()
    class Connection:
        def execute(self, sql, *args):
            if sql.startswith("SELECT COUNT(c20)"):
                raise profiler.duckdb.Error("simulated aggregate failure")
            return real.execute(sql, *args)

        def close(self):
            real.close()
    monkeypatch.setattr(profiler.duckdb, "connect", lambda **kw: Connection())
    profile = profiler.profile_parquet_out_of_core(path)
    assert profile["total_rows"] == 1
    assert profile["profile_status"] == "partial"
    assert profile["columns"]["x0"]["null_count"] == 0
    assert profile["columns"]["x20"]["null_count"] is None


def test_constant_baseline_compares_target_and_excludes_nonfinite():
    baseline = pl.Series([1.] * 10)
    result = psi(baseline, pl.Series([1.] * 5 + [99.] * 5 + [np.nan, np.inf]))
    assert result == {"psi": None, "status": "constant_baseline_shift", "fraction_changed": 0.5}
    assert psi(baseline, baseline)["status"] == "constant_distribution"
    assert psi(baseline, pl.Series([np.inf] * 10))["status"] == "insufficient_data"


def test_batch_scoring_uses_training_representation():
    columns = ["amount", "group"]
    metadata = ModelArtifactMetadata("fixture", "regression", "y", columns, {}, "")
    rules = {"version": 1, "feature_names": columns, "numeric_medians": {"amount": 5.0},
             "categorical_maps": {"group": {"1": 7}}, "scaler_center": [1, 1], "scaler_scale": [2, 2]}
    class Model:
        def predict(self, x):
            return np.sum(x, axis=1)
    frame = pl.DataFrame({"group": [1, 4], "amount": ["3", None]})
    scorer = BatchInferenceEngine()
    scored, outcome = scorer.score_dataframe(Model(), metadata, frame, rules)
    assert outcome.success
    assert scored["predicted_y"].to_list() == [4.0, 1.5]
    assert not scorer.score_dataframe(Model(), metadata, frame, {})[1].success
    assert not scorer.score_dataframe(Model(), metadata, frame, dict(rules, scaler_scale=[2]))[1].success


def test_hosted_code_execution_is_closed(monkeypatch):
    from app.core.config import settings
    from app.services.sandboxed_analyst import SandboxedAnalystAgent
    monkeypatch.setattr(settings, "ENVIRONMENT", "production")
    monkeypatch.setattr(settings, "ENABLE_CODE_EXECUTION", True)
    assert not settings.local_code_execution_allowed
    assert not SandboxedAnalystAgent().execute_polars("result = 1", pl.DataFrame({"x": [1]})).success


def test_hosted_identity_requires_trusted_proxy(monkeypatch):
    from app.core.auth import get_authenticated_owner_id
    from app.core.config import settings
    monkeypatch.setattr(settings, "ENVIRONMENT", "production")
    monkeypatch.setattr(settings, "API_KEY", "fixture")
    monkeypatch.setattr(settings, "TRUST_IDENTITY_HEADERS", None)
    request = SimpleNamespace(headers={"x-user-id": "alice"})
    assert get_authenticated_owner_id(request) == "api-key:shared"
    monkeypatch.setattr(settings, "TRUST_IDENTITY_HEADERS", True)
    assert get_authenticated_owner_id(request) == "alice"


def test_sensitive_categories_are_masked_before_prompt_rendering():
    from app.services.llm_insight import _build_prompt
    _, prompt = _build_prompt({"categorical_distribution": {"email": {"sam@example.test": 2}}})
    assert "sam@example.test" not in prompt
    assert "[REDACTED_EMAIL]" in prompt


def test_graph_cache_capacity_and_replacement():
    from app.services.rag_service import EnhancedRAGService
    service = EnhancedRAGService.__new__(EnhancedRAGService)
    service.config = SimpleNamespace(MAX_CACHE_SIZE=2)
    service._graph_cache = {}
    service._graph_cache_lock = threading.Lock()
    for key in ["a", "b", "a", "c"]:
        service._cache_graph(key, object())
    assert list(service._graph_cache) == ["a", "c"]


def test_pipeline_failure_and_disabled_steps(monkeypatch):
    from app.services.analysis_config import AnalysisConfig
    from app.services.analysis.core import analyze_dataset
    from app.services import analysis_pipeline as pipeline

    class FailingStep:
        name = "confidence_scores"

        def __call__(self, df, result):
            raise ValueError("fixture")

    monkeypatch.setattr(pipeline, "DEFAULT_STEPS", (FailingStep(), pipeline.SchemaStep()))
    config = AnalysisConfig(enable_smart_schema=False, enable_correlation=False,
                            enable_time_series=False, enable_outliers=False)
    result = analyze_dataset(pl.DataFrame({"x": [1, 2, 4]}), config=config)
    assert result["analysis_steps"] == [{"name": "confidence_scores", "status": "failed"},
                                        {"name": "smart_schema", "status": "disabled"}]
    assert result["ml_readiness"] == {}


def test_fk_remediation_preserves_nullable_keys():
    from app.services.foreign_key_integrity import detect_foreign_key_violations
    parent = pl.DataFrame({"pk": [1]})
    child = pl.DataFrame({"fk": [1, None, 9]})
    result = detect_foreign_key_violations(parent, child, "pk", "fk")
    fixture = {"parent_table": parent, "child_table": child, "pl": pl}
    exec(result["fix_code"], {"__builtins__": {}}, fixture)
    assert fixture["child_table"]["fk"].to_list() == [1, None]


@pytest.mark.asyncio
async def test_cancelled_upload_retires_provider_artifact(tmp_path, monkeypatch):
    import asyncio
    from io import BytesIO
    from fastapi import UploadFile
    from app.services.storage import StorageProvider
    monkeypatch.chdir(tmp_path)
    started = threading.Event()
    release = threading.Event()
    deleted = []

    class Provider:
        def save_upload(self, stream, filename):
            started.set()
            assert release.wait(5)
            assert stream.read() == b"a,b\n1,2"
            return "staged"

        def delete(self, ref):
            deleted.append(ref)

    file = UploadFile(BytesIO(b"a,b\n1,2"), filename="sample.csv")
    task = asyncio.create_task(StorageProvider.save_upload_streaming(Provider(), file, file.filename, 1024))
    try:
        assert await asyncio.to_thread(started.wait, 5)
        task.cancel()
        await asyncio.sleep(0)
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert deleted == ["staged"]
    assert not list((tmp_path / "temp_uploads").iterdir())


def test_rag_graph_cache_tracks_committed_reference(monkeypatch):
    from app.services.rag_service import EnhancedRAGService, DatasetGraphStore
    from app.services import storage
    service = EnhancedRAGService.__new__(EnhancedRAGService)
    service.config = SimpleNamespace(MAX_CACHE_SIZE=2, CACHE_TTL_SECONDS=60)
    service._graph_cache = {}
    service._graph_cache_lock = threading.Lock()
    monkeypatch.setattr(storage, "get_storage_provider", lambda: SimpleNamespace(get_absolute_path=lambda ref: ref))
    loads = []
    def load(task, path):
        loads.append(path)
        return object()
    monkeypatch.setattr(DatasetGraphStore, "load_from_file", load)
    old = service._get_or_load_graph_store("job", {"graph_file_ref": "old"})
    new = service._get_or_load_graph_store("job", {"graph_file_ref": "new"})
    assert new is not old
    assert service._get_or_load_graph_store("job", {"graph_file_ref": "new"}) is new
    assert loads == ["old", "new"]
