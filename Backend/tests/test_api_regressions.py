import asyncio
import gzip
import json
import os
import time
from io import BytesIO
from unittest.mock import AsyncMock
from uuid import uuid4

import polars as pl
import pytest
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.testclient import TestClient
from openpyxl import Workbook

from app import db, main
from app.api.routes import analytics, report, snowflake, upload
from app.services import storage, task_manager
from app.services.snowflake import state
from app.services.task_manager import Job, TaskStatus


def test_report_path_must_be_within_output_directory(tmp_path, monkeypatch):
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    sibling = tmp_path / "outputs-untrusted" / "report.pdf"
    sibling.parent.mkdir()
    sibling.touch()
    monkeypatch.setattr(report, "ALLOWED_OUTPUT_DIR", str(outputs.resolve()))

    with pytest.raises(HTTPException, match="Access denied"):
        report._validate_report_path(str(sibling))


@pytest.mark.anyio
async def test_report_status_returns_download_url_not_server_path(tmp_path, monkeypatch):
    pdf_path = tmp_path / "report.pdf"
    pdf_path.write_bytes(b"%PDF")
    task_id = str(uuid4())
    job = Job(id=task_id, status=TaskStatus.COMPLETED, message="done", report_path=str(pdf_path), report_status="ready")

    async def get_job(_task_id):
        return job

    monkeypatch.setattr(report, "ALLOWED_OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(report.title_task_manager, "get_job_async", get_job)
    response = await report.get_report_status(task_id)

    assert response == {"status": "ready", "download_url": f"/api/jobs/{task_id}/report"}


@pytest.mark.anyio
async def test_batch_size_validation_limits_total_upload_size(monkeypatch):
    monkeypatch.setattr(upload.settings, "MAX_UPLOAD_SIZE_MB", 1)
    files = [
        UploadFile(filename="one.csv", file=BytesIO(b"a" * 700_000)),
        UploadFile(filename="two.csv", file=BytesIO(b"b" * 700_000)),
    ]

    with pytest.raises(HTTPException) as exc:
        await upload._validate_upload_sizes(files)

    assert exc.value.status_code == 413


@pytest.fixture
def local_api(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(db.settings, "DATABASE_URL", "")
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "tasks.db"))
    monkeypatch.setattr(upload.limiter, "enabled", False)
    monkeypatch.setattr(task_manager, "publish_update", lambda *_: None)
    db.init_db()

    provider = storage.LocalStorageProvider()
    monkeypatch.setattr(task_manager, "storage", provider)
    monkeypatch.setattr(upload, "storage", provider)
    monkeypatch.setattr(storage, "get_storage_provider", lambda: provider)
    monkeypatch.setattr(report, "ALLOWED_OUTPUT_DIR", str(tmp_path / "outputs"))
    dispatch = AsyncMock()
    monkeypatch.setattr(upload, "dispatch_task", dispatch)

    app = FastAPI()
    for route in (analytics, report, snowflake, upload):
        app.include_router(route.router, prefix="/api")
    app.dependency_overrides[upload.verify_api_key] = lambda: None
    with TestClient(app) as client:
        yield client, provider, dispatch


@pytest.mark.parametrize("filename", ["unsupported.txt", "incorrect.xlsx"])
def test_invalid_batch_creates_no_jobs_and_cleans_staged_files(local_api, filename):
    client, provider, dispatch = local_api
    response = client.post("/api/upload/batch", files=[
        ("files", ("valid.csv", b"id,amount\n1,2\n")),
        ("files", (filename, b"ordinary text")),
    ])

    assert response.status_code == 400
    dispatch.assert_not_awaited()
    assert not list(provider.base_dir.iterdir())
    with db.get_db_connection() as conn:
        assert conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 0


def test_batch_returns_job_ids_if_one_dispatch_fails(local_api):
    client, _, dispatch = local_api
    dispatch.side_effect = ["queued", RuntimeError("Queue unavailable")]
    response = client.post("/api/upload/batch", files=[
        ("files", ("first.csv", b"id,amount\n1,2\n")),
        ("files", ("second.csv", b"id,amount\n2,3\n")),
    ])

    assert response.status_code == 200
    payload = response.json()
    assert len(payload["task_ids"]) == 2
    assert "error" not in payload["tasks"][0]
    assert payload["tasks"][1]["error"]
    failed_job = task_manager.title_task_manager.get_job(payload["task_ids"][1])
    assert failed_job.status == TaskStatus.FAILED


def test_batch_status_keeps_inspections_independent(local_api):
    client, _, dispatch = local_api
    batch = client.post("/api/upload/batch", files=[
        ("files", ("first.csv", b"id,amount\n1,2\n")),
        ("files", ("second.csv", b"id,amount\n2,3\n")),
    ]).json()
    path = f"/api/upload/batch/{batch['batch_id']}"
    first, second = batch["task_ids"]
    manager = task_manager.title_task_manager
    manager.update_status(first, TaskStatus.WAITING_FOR_USER, {"quality_report": {}})
    status = client.get(path)
    assert status.status_code == 200
    assert dispatch.await_count == 2
    assert {entry["task_id"]: entry["status"] for entry in status.json()["tasks"]} == {
        first: "waiting_for_user", second: "pending",
    }


@pytest.mark.parametrize("filenames", [("orders.csv", "orders.csv"), ("order a.csv", "order_a.csv")])
def test_join_rejects_filenames_that_would_overwrite_an_input(local_api, filenames):
    client, provider, dispatch = local_api
    response = client.post("/api/upload/join", data={"join_key": "id"}, files=[
        ("files", (filenames[0], b"id,first_period\n1,10\n")),
        ("files", (filenames[1], b"id,second_period\n1,20\n")),
    ])

    assert response.status_code == 400
    assert "distinct filenames" in response.json()["detail"]
    dispatch.assert_not_awaited()
    assert not list(provider.base_dir.iterdir())


def test_join_preview_returns_headers_from_the_actual_file_format(local_api):
    client, _, _ = local_api
    workbook = Workbook()
    workbook.active.append(["Order ID", "Amount"])
    workbook.active.append([1, 2])
    excel = BytesIO()
    workbook.save(excel)
    data = pl.DataFrame({"Order ID": [1], "Amount": [2]})
    parquet = BytesIO()
    data.write_parquet(parquet)
    response = client.post("/api/upload/inspect-headers", files=[
        ("files", ("orders.xlsx", excel.getvalue())),
        ("files", ("orders.parquet", parquet.getvalue())),
        ("files", ("orders.arrow", data.write_ipc(None).getvalue())),
        ("files", ("orders.tsv", b"Order ID\tAmount\n1\t2\n")),
        ("files", ("orders.csv", b"Order ID;Amount\n1;2\n")),
    ])

    assert response.status_code == 200
    assert [item["columns"] for item in response.json()["files"]] == [["Order ID", "Amount"]] * 5

    compressed = client.post("/api/upload/inspect-headers", files=[
        ("files", ("orders.tsv.gz", gzip.compress(b"Order ID\tAmount\n1\t2\n"))),
    ])
    assert compressed.status_code == 200
    assert compressed.json()["files"] == [{
        "filename": "orders.tsv.gz", "columns": ["Order ID", "Amount"], "join_columns": ["order_id", "amount"],
    }]


def test_join_uses_compressed_tab_separated_headers(local_api):
    client, provider, dispatch = local_api
    joined = client.post("/api/upload/join", data={"join_key": "id"}, files=[
        ("files", ("orders.tsv.gz", gzip.compress(b"id\tamount\n1\t2\n"))),
        ("files", ("customers.csv", b"id,customer\n1,Ada\n")),
    ])
    assert joined.status_code == 200, joined.text
    output = provider.get_absolute_path(dispatch.await_args.args[2])
    assert pl.read_parquet(output).to_dicts() == [{"id": "1", "amount": 2, "customer": "Ada"}]


def test_legacy_join_uses_selected_key_even_with_an_old_mapping(local_api):
    client, provider, dispatch = local_api
    files = [
        ("files", ("orders.csv", b"id,account_id,amount\n1,10,42\n2,20,99\n")),
        ("files", ("accounts.csv", b"id,account_id,customer\n1,20,Ada\n2,10,Sam\n")),
    ]
    invalid = client.post("/api/upload/join", files=files, data={"join_key": "missing"})
    assert invalid.status_code == 400
    dispatch.assert_not_awaited()

    joined = client.post("/api/upload/join", files=files, data={
        "join_key": "account_id", "key_mapping": '{"orders.csv":"id","accounts.csv":"id"}',
    })
    assert joined.status_code == 200, joined.text
    result = pl.read_parquet(provider.get_absolute_path(dispatch.await_args.args[2]))
    assert dict(zip(result["customer"], result["amount"])) == {"Ada": 99, "Sam": 42}


def test_preview_and_audit_share_the_explicit_three_dataset_plan(local_api, monkeypatch):
    client, provider, dispatch = local_api
    parquet = BytesIO()
    pl.DataFrame({"id": [100], "region": ["001"]}).write_parquet(parquet)
    files = [
        ("files", ("orders.csv", b"order_id,customer_id\n1,10\n2,99\n")),
        ("files", ("customers.csv", b"id,region_id\n10,100\n20,200\n")),
        ("files", ("regions.parquet", parquet.getvalue())),
    ]
    plan = [
        {"left_file": 0, "left_key": "customer_id", "right_file": 1, "right_key": "id", "how": "inner"},
        {"left_file": 1, "left_key": "region_id", "right_file": 2, "right_key": "id", "how": "inner"},
    ]
    parameters = {"relationships": json.dumps(plan)}
    preview = client.post("/api/upload/join/preview", files=files, data=parameters)
    assert preview.status_code == 200, preview.text
    dispatch.assert_not_awaited()
    assert not list(provider.base_dir.iterdir())
    result = preview.json()
    assert [entry["rows"] for entry in result["files"]] == [2, 2, 1]
    assert result["steps"][0]["left_unmatched"] == 1
    assert result["steps"][0]["right_unmatched"] == 1
    assert result["steps"][1]["left_file"] == 1
    assert result["output_rows"] == 1

    scheduled = client.post("/api/upload/join", files=files, data=parameters)
    assert scheduled.status_code == 200, scheduled.text
    _, task, ref, name = dispatch.await_args.args
    assert scheduled.json()["task_id"] == task
    assert name.endswith(".parquet")
    staged = pl.read_parquet(provider.get_absolute_path(ref))
    assert staged.height == result["output_rows"]
    assert staged["region"].to_list() == ["001"]
    assert staged["region"].dtype == pl.String
    from app import tasks_arq

    monkeypatch.setattr(tasks_arq, "storage", provider)
    asyncio.run(tasks_arq.inspect_file_task(None, task, ref, name))
    inspected = task_manager.title_task_manager.get_job(task)
    assert inspected.status == TaskStatus.WAITING_FOR_USER
    assert inspected.result["quality_report"]["preview"][0]["region"] == "001"


def test_join_preview_reports_row_multiplication(local_api):
    client, _, dispatch = local_api
    response = client.post("/api/upload/join/preview", files=[
        ("files", ("orders.csv", b"id,invoice\n10,1\n10,2\n")),
        ("files", ("payments.csv", b"id,payment\n10,11\n10,12\n10,13\n")),
    ], data={"relationships": json.dumps([
        {"left_file": 0, "left_key": "id", "right_file": 1, "right_key": "id", "how": "full"},
    ])})
    assert response.status_code == 200, response.text
    step = response.json()["steps"][0]
    assert (step["matched_pairs"], step["extra_matches"], step["output_rows"]) == (6, 4, 6)
    dispatch.assert_not_awaited()


def test_join_preview_rejects_expansion_before_audit_dispatch(local_api):
    client, _, dispatch = local_api
    response = client.post("/api/upload/join/preview", files=[
        ("files", ("orders.csv", b"id\n" + b"10\n" * 750)),
        ("files", ("payments.csv", b"id\n" + b"10\n" * 750)),
    ], data={"relationships": json.dumps([
        {"left_file": 0, "left_key": "id", "right_file": 1, "right_key": "id", "how": "inner"},
    ])})
    assert response.status_code == 400, response.text
    assert "562,500 rows" in response.json()["detail"]
    dispatch.assert_not_awaited()


def test_startup_and_upload_cleanup_preserve_completed_audits(local_api, tmp_path, monkeypatch):
    client, provider, _ = local_api
    manager = task_manager.title_task_manager
    task_id = manager.create_job("older_audit.csv")
    parquet = BytesIO()
    pl.DataFrame({"id": [1]}).write_parquet(parquet)
    cleaned = provider.save_upload(parquet, f"cleaned_{task_id}.parquet")
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    pdf = outputs / "audit.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    manager.complete_job(task_id, {"cleaned_file_ref": cleaned}, report_path=str(pdf))
    result_ref = manager.get_job(task_id).result_path
    stale_upload = provider.save_upload(BytesIO(b"id\n2\n"), "old.csv")
    old = time.time() - 90000
    for path in (cleaned, result_ref, pdf, stale_upload):
        os.utime(path, (old, old))

    with TestClient(FastAPI(lifespan=main.lifespan)):
        assert not os.path.exists(stale_upload)
        assert all(os.path.isfile(path) for path in (cleaned, result_ref, pdf))

    monkeypatch.setattr(upload, "_last_cleanup_time", 0)
    assert client.post("/api/upload", files={"file": ("new.csv", b"id\n3\n")}).status_code == 200
    assert all(os.path.isfile(path) for path in (cleaned, result_ref, pdf))
    assert client.get(f"/api/analytics/explore/{task_id}/schema").status_code == 200
    assert client.get(f"/api/jobs/{task_id}/report").status_code == 200


def test_database_storage_cleanup_preserves_job_dataset_references(local_api, monkeypatch):
    provider = storage.DatabaseStorageProvider()
    monkeypatch.setattr(task_manager, "storage", provider)
    manager = task_manager.title_task_manager
    audited = manager.create_job("completed.csv")
    cleaned = provider.save_upload(BytesIO(b"id\n1\n"), "cleaned.csv")
    manager.complete_job(audited, {"cleaned_file_ref": cleaned})
    pending = manager.create_job("awaiting_review.csv")
    source = provider.save_upload(BytesIO(b"id\n2\n"), "awaiting_review.csv")
    manager.update_status(pending, TaskStatus.WAITING_FOR_USER, {"_file_ref": source})
    unused = provider.save_upload(BytesIO(b"id\n3\n"), "unused.csv")
    with db.get_db_connection() as conn:
        conn.execute("UPDATE file_store SET created_at = ?", ("2000-01-01 00:00:00",))
        conn.commit()

    provider.purge_stale_files()

    assert os.path.isfile(provider.get_absolute_path(cleaned))
    assert os.path.isfile(provider.get_absolute_path(source))
    with pytest.raises(FileNotFoundError):
        provider.get_absolute_path(unused)


def test_report_status_and_download_agree_when_storage_file_is_deleted(local_api):
    client, provider, _ = local_api
    manager = task_manager.title_task_manager
    task_id = manager.create_job("report_source.csv")
    pdf = provider.save_upload(BytesIO(b"%PDF-1.4\n"), "report.pdf")
    manager.complete_job(task_id, {"report_file_ref": pdf})
    path = f"/api/jobs/{task_id}/report"

    assert client.get(f"{path}/status").json()["status"] == "ready"
    assert client.get(path).status_code == 200
    assert provider.delete(pdf)
    assert client.get(f"{path}/status").json()["status"] == "not_started"
    assert client.get(path).status_code == 404

    manager.set_report_status(task_id, "generating")
    assert client.get(f"{path}/status").json()["status"] == "generating"
    assert client.get(path).status_code == 202


def test_snowflake_delete_waits_for_durable_cancellation(local_api):
    client, provider, _ = local_api
    manager = task_manager.title_task_manager
    task_id = manager.create_job("orders.parquet")
    state.create_import(task_id, "fixture-session")
    state.set_import_phase(task_id, "downloading", "fixture-query")
    stage_dir = provider.base_dir / "snowflake"
    stage_dir.mkdir()
    stage_path = stage_dir / "orders.parquet"
    stage_path.touch()
    path = f"/api/snowflake/extract/{task_id}"

    pending = client.delete(path)
    assert pending.status_code == 202
    assert pending.json()["status"] == "CANCELLING"
    assert state.get_import(task_id)["cancel_requested"]
    assert not state.set_import_phase(task_id, "finalizing")
    assert stage_path.exists()
    assert state.set_import_phase(task_id, "cancelled")
    deleted = client.delete(path)
    assert deleted.status_code == 200
    assert deleted.json()["status"] == "DELETED"
    assert not stage_path.exists()
