"""Set GETREPORT_TEST_POSTGRES_URL for a disposable database. SQLite is the default."""
import asyncio
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import pytest
from fastapi import HTTPException

from app import db
from app.services import task_manager as tm
from app.services.storage import LocalStorageProvider


@pytest.fixture
def job_state(tmp_path, monkeypatch):
    monkeypatch.setattr(db.settings, "DATABASE_URL", os.environ.get("GETREPORT_TEST_POSTGRES_URL", ""))
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "jobs.db"))
    db.init_db()
    store = LocalStorageProvider(str(tmp_path / "artifacts"))
    monkeypatch.setattr(tm, "storage", store)
    events = []
    monkeypatch.setattr(tm, "publish_update", lambda key, value: events.append(value))
    manager = tm.TaskManager()
    key = manager.create_job("orders.csv")
    manager.update_status(key, tm.TaskStatus.WAITING_FOR_USER, {"revision": 0})
    return manager, manager.get_job(key), events, store


def test_two_reviewers_from_one_snapshot(job_state):
    manager, job, events, store = job_state
    start = threading.Barrier(2)

    def save(value):
        start.wait(timeout=10)
        try:
            asyncio.run(manager.update_result_async(job.id, {"revision": value}, expected_version=job.version))
            return value
        except tm.JobWriteConflict:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        winners = [value for value in pool.map(save, (1, 2)) if value]
    assert len(winners) == 1
    current = manager.get_job(job.id)
    assert current.result == {"revision": winners[0]}
    assert current.version == job.version + 1
    assert len(events) == 2
    assert len(list(store.artifacts_dir.glob("*"))) == 1
    with pytest.raises(tm.JobWriteConflict):
        manager.complete_job(job.id, {"revision": 9}, source_job=job)
    assert manager.get_job(job.id).result == current.result
    assert len(events) == 2


def test_worker_progress_and_missing_job(job_state):
    manager, job, events, store = job_state
    manager.update_progress(job.id, 90)
    manager.complete_job(job.id, {"revision": 1}, source_job=job)
    assert manager.get_job(job.id).result == {"revision": 1}
    count = len(events)
    with pytest.raises(HTTPException) as ex:
        manager.update_status("missing", tm.TaskStatus.COMPLETED, {"x": 1})
    assert ex.value.status_code == 404
    assert len(events) == count
    assert len(list(store.artifacts_dir.glob("*"))) == 1


@pytest.mark.parametrize("committed", [True, False])
def test_ambiguous_commit_keeps_referenced_result(job_state, monkeypatch, committed):
    manager, job, events, _ = job_state
    factory = db.get_db_connection

    @contextmanager
    def connection():
        with factory() as conn:
            class Connection:
                execute = conn.execute

                def commit(self):
                    if committed:
                        conn.commit()
                    raise OSError("lost acknowledgement")
            yield Connection()

    monkeypatch.setattr(tm, "get_db_connection", connection)
    if committed:
        manager.update_status(job.id, tm.TaskStatus.COMPLETED, {"revision": 1})
        assert manager.get_job(job.id).result == {"revision": 1}
        assert len(events) == 2
    else:
        with pytest.raises(tm.JobCommitUncertain):
            manager.update_status(job.id, tm.TaskStatus.COMPLETED, {"revision": 1})
        assert manager.get_job(job.id).result == {"revision": 0}
        assert len(events) == 1


def test_storage_failure_preserves_result(job_state, monkeypatch):
    manager, job, events, store = job_state
    def fail(*args):
        raise OSError("simulated storage outage")
    monkeypatch.setattr(store, "save_upload", fail)
    with pytest.raises(OSError):
        manager.update_status(job.id, tm.TaskStatus.COMPLETED, {"revision": 1})
    assert manager.get_job(job.id).result == job.result
    assert len(events) == 1

@pytest.mark.asyncio
async def test_lineage_competitors_publish_one_graph(job_state, monkeypatch):
    from app.api.routes import graph
    manager, job, _, storage = job_state
    barrier = threading.Barrier(2)

    class TestGraph:
        def attach_sql(self, sql, dialect):
            self.sql = sql
            barrier.wait(timeout=10)
            return {"nodes": [sql], "edges": []}

        def cluster(self):
            pass

        def to_json(self):
            return self.sql

    monkeypatch.setattr(graph, "title_task_manager", manager)
    monkeypatch.setattr(graph, "_graph_from_job", lambda job: TestGraph())
    monkeypatch.setattr(graph, "get_storage_provider", lambda: storage)

    async def submit(sql):
        try:
            await graph.ingest_sql_lineage(None, job.id, graph.SQLLineageRequest(sql=sql))
            return sql
        except tm.JobWriteConflict:
            return None

    try:
        outcomes = await asyncio.gather(submit("select 1"), submit("select 2"))
    finally:
        if db.settings.DATABASE_URL:
            await db.close_async_db()
    wins = [sql for sql in outcomes if sql]
    assert len(wins) == 1
    published = manager.get_job(job.id).result["graph_file_ref"]
    with open(storage.get_absolute_path(published), encoding="utf-8") as graph_file:
        assert graph_file.read() == wins[0]
    assert len(list(storage.artifacts_dir.glob("*"))) == 2
