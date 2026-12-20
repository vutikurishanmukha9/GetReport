import asyncio
import abc
import os
import shutil
import uuid
import hashlib
import time
import logging
from pathlib import Path
from tempfile import mkstemp
from typing import BinaryIO, Optional
from fastapi import UploadFile, HTTPException

from app.core.config import settings
from app.core.file_validation import verify_header_bytes

logger = logging.getLogger(__name__)


def _upload_suffix(filename: str) -> str:
    """Preserve the tab delimiter hint when assigning storage filenames."""
    return ".tsv.gz" if filename.lower().endswith(".tsv.gz") else Path(filename).suffix


class StorageProvider(abc.ABC):
    """
    Abstract base class for file storage (Local, S3, Azure, etc.)
    """

    @abc.abstractmethod
    def save_upload(self, file_obj: BinaryIO, filename: str) -> str:
        """
        Save an uploaded file and return a reference path/ID.
        """
        pass

    async def save_upload_streaming(
        self,
        file: UploadFile,
        filename: str,
        max_bytes: int
    ) -> tuple[str, str, int]:
        """
        Stream file in 64KB chunks in a single pass:
        - Validates magic header signature on first chunk.
        - Calculates SHA-256 binary hash.
        - Enforces size limit without secondary file read passes.
        - Writes directly to storage destination.
        
        Returns: (file_ref, file_hash, total_bytes)
        """
        import tempfile
        hasher = hashlib.sha256()
        total_bytes = 0
        first_chunk = True
        
        # Stream chunks directly to a temporary file on disk (zero heap accumulation)
        temp_dir = os.path.abspath("temp_uploads")
        os.makedirs(temp_dir, exist_ok=True)
        
        fd, temp_file_path = tempfile.mkstemp(dir=temp_dir, prefix="stream_", suffix=_upload_suffix(filename))
        try:
            with open(fd, "wb") as disk_file:
                while chunk := await file.read(64 * 1024):
                    total_bytes += len(chunk)
                    if total_bytes > max_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail=f"File too large. Max size: {settings.MAX_UPLOAD_SIZE_MB}MB"
                        )
                    if first_chunk:
                        verify_header_bytes(chunk[:16], filename)
                        first_chunk = False
                    hasher.update(chunk)
                    disk_file.write(chunk)
            
            with open(temp_file_path, "rb") as disk_reader:
                # Keep the staged stream alive until the provider finishes, even
                # if the request is cancelled during a blocking driver call.
                write = asyncio.create_task(asyncio.to_thread(self.save_upload, disk_reader, filename))
                try:
                    file_ref = await asyncio.shield(write)
                except asyncio.CancelledError:
                    ref = await write
                    await asyncio.to_thread(self.delete, ref)
                    raise
        finally:
            if os.path.exists(temp_file_path):
                try:
                    os.remove(temp_file_path)
                except Exception:
                    pass

        return file_ref, hasher.hexdigest(), total_bytes

    @abc.abstractmethod
    def get_absolute_path(self, file_ref: str) -> str:
        """
        Get absolute local path for processing.
        For S3, this might involve downloading to a temp file first.
        """
        pass
        
    @abc.abstractmethod
    def delete(self, file_ref: str) -> bool:
        """
        Delete the file.
        """
        pass

    def purge_stale_files(self, max_age_seconds: int = 86400) -> int:
        """
        Purge temporary files older than max_age_seconds.
        Subclasses can override to clean underlying storage.
        """
        return 0

class LocalStorageProvider(StorageProvider):
    """
    Stores files on the local filesystem.
    Suitable for development or single-server deployment.
    """
    _DURABLE_SUFFIXES = ("_result.json", "_graph.json", ".pdf")
    _DURABLE_PREFIXES = ("cleaned_",)

    def __init__(self, base_dir: str = "temp_uploads"):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir = self.base_dir / "artifacts"

    @classmethod
    def _is_durable_artifact(cls, filename: str) -> bool:
        name = Path(filename or "").name.lower()
        return name.endswith(cls._DURABLE_SUFFIXES) or name.startswith(cls._DURABLE_PREFIXES)

    def save_upload(self, file_obj: BinaryIO, filename: str) -> str:
        # Create a unique filename to prevent collisions
        ext = _upload_suffix(filename)
        unique_name = f"{uuid.uuid4()}{ext}"
        if self._is_durable_artifact(filename):
            self.artifacts_dir.mkdir(parents=True, exist_ok=True)
            target_path = self.artifacts_dir / unique_name
        else:
            target_path = self.base_dir / unique_name

        try:
            file_obj.seek(0)
        except Exception:
            pass

        with open(target_path, "wb") as buffer:
            shutil.copyfileobj(file_obj, buffer)

        return str(target_path)

    async def save_upload_streaming(
        self,
        file: UploadFile,
        filename: str,
        max_bytes: int
    ) -> tuple[str, str, int]:
        ext = _upload_suffix(filename)
        unique_name = f"{uuid.uuid4()}{ext}"
        target_path = self.base_dir / unique_name
        
        hasher = hashlib.sha256()
        total_bytes = 0
        first_chunk = True
        
        try:
            with open(target_path, "wb") as out_file:
                while chunk := await file.read(64 * 1024):
                    total_bytes += len(chunk)
                    if total_bytes > max_bytes:
                        out_file.close()
                        if target_path.exists():
                            target_path.unlink(missing_ok=True)
                        raise HTTPException(
                            status_code=413,
                            detail=f"File too large. Max size: {settings.MAX_UPLOAD_SIZE_MB}MB"
                        )
                    
                    if first_chunk:
                        verify_header_bytes(chunk[:16], filename)
                        first_chunk = False
                    
                    hasher.update(chunk)
                    out_file.write(chunk)
        except (Exception, asyncio.CancelledError):
            if target_path.exists():
                try:
                    target_path.unlink(missing_ok=True)
                except Exception:
                    pass
            raise
            
        return str(target_path), hasher.hexdigest(), total_bytes

    def get_absolute_path(self, file_ref: str) -> str:
        # Strictly sanitize and resolve path within base_dir
        if not file_ref or not isinstance(file_ref, str) or not file_ref.strip() or "\x00" in file_ref:
            raise ValueError(f"Invalid file reference: {file_ref!r}")

        base_resolved = self.base_dir.resolve()

        # Check if file_ref directly points to an existing file within base_dir (including artifacts/)
        try:
            candidate = Path(file_ref).resolve()
            if candidate.is_relative_to(base_resolved) and candidate.exists():
                return str(candidate)
        except Exception:
            pass

        # Strip directory components to avoid path traversal for simple filenames
        safe_filename = Path(file_ref).name
        if not safe_filename or safe_filename in (".", ".."):
            raise ValueError(f"Invalid file reference: {file_ref!r}")

        artifacts_candidate = (self.artifacts_dir / safe_filename).resolve()
        if artifacts_candidate.is_relative_to(base_resolved) and artifacts_candidate.exists():
            return str(artifacts_candidate)

        target_path = (self.base_dir / safe_filename).resolve()

        if not target_path.is_relative_to(base_resolved):
            raise ValueError(f"Path traversal detected in file reference: {file_ref}")

        return str(target_path)

    def delete(self, file_ref: str) -> bool:
        try:
            abs_path = self.get_absolute_path(file_ref)
            if os.path.exists(abs_path):
                os.remove(abs_path)
                return True
            return False
        except Exception as err:
            logger.warning("Failed to delete local file '%s': %s", file_ref, err)
            return False

    def purge_stale_files(self, max_age_seconds: int = 86400) -> int:
        """
        Deletes files in the upload directory older than max_age_seconds.
        Mitigates CWE-400 / CWE-775 unbounded disk accumulation.
        """
        now = time.time()
        count = 0
        try:
            for item in self.base_dir.iterdir():
                if item.is_file():
                    try:
                        file_age = now - item.stat().st_mtime
                        if file_age > max_age_seconds:
                            item.unlink(missing_ok=True)
                            count += 1
                    except Exception as err:
                        logger.warning(f"Failed to purge stale file {item.name}: {err}")
            if count > 0:
                logger.info(f"Purged {count} stale upload file(s) (> {max_age_seconds}s) from {self.base_dir}")
        except Exception as e:
            logger.error(f"Error purging stale files in {self.base_dir}: {e}")
        return count

# ─── Factory ─────────────────────────────────────────────────────────────────

class S3StorageProvider(StorageProvider):
    """
    Stores files in AWS S3.
    Requires: boto3
    """
    def __init__(self):
        try:
            import boto3
            self.s3 = boto3.client(
                "s3",
                aws_access_key_id=settings.AWS_ACCESS_KEY_ID,
                aws_secret_access_key=settings.AWS_SECRET_ACCESS_KEY,
                region_name=settings.AWS_REGION
            )
            self.bucket = settings.AWS_BUCKET_NAME
        except ImportError:
            raise ImportError("boto3 is required for S3StorageProvider. pip install boto3")

    def save_upload(self, file_obj: BinaryIO, filename: str) -> str:
        # Create a unique key
        ext = _upload_suffix(filename)
        unique_key = f"uploads/{uuid.uuid4()}{ext}"
        
        # Upload
        try:
            # Check if file_obj is bytes or specific wrapper
            # file_obj from UploadFile is SpooledTemporaryFile
            file_obj.seek(0)
            self.s3.upload_fileobj(file_obj, self.bucket, unique_key)
            return unique_key
        except Exception as e:
            raise RuntimeError(f"S3 Upload failed: {e}")

    def get_absolute_path(self, file_ref: str) -> str:
        if not file_ref or not isinstance(file_ref, str) or not file_ref.strip() or "\x00" in file_ref:
            raise ValueError(f"Invalid S3 file reference: {file_ref!r}")
        from botocore.exceptions import ClientError

        safe_name = Path(file_ref).name
        if not safe_name or safe_name in (".", ".."):
            raise ValueError(f"Invalid S3 file reference: {file_ref!r}")

        local_cache_dir = Path("temp_cache")
        local_cache_dir.mkdir(exist_ok=True)
        local_path = local_cache_dir / safe_name

        if not local_path.exists():
            fd, tmp_path = mkstemp(dir=str(local_cache_dir), prefix=".tmp_s3_")
            os.close(fd)
            try:
                self.s3.download_file(self.bucket, file_ref, tmp_path)
                os.replace(tmp_path, local_path)
            except Exception as e:
                if os.path.exists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except Exception:
                        pass
                if isinstance(e, ClientError) and e.response.get("Error", {}).get("Code") in {"404", "NoSuchKey", "NotFound"}:
                    raise FileNotFoundError(f"S3 file {file_ref} not found") from e
                raise RuntimeError(f"S3 Download failed: {e}") from e

        return str(local_path.absolute())

    def delete(self, file_ref: str) -> bool:
        safe_name = Path(file_ref or "").name
        if safe_name and safe_name not in (".", ".."):
            cached = Path("temp_cache") / safe_name
            if cached.exists():
                try:
                    cached.unlink()
                except Exception as cache_err:
                    logger.warning("Failed to remove S3 temp_cache file '%s': %s", safe_name, cache_err)
        try:
            self.s3.delete_object(Bucket=self.bucket, Key=file_ref)
            return True
        except Exception as err:
            logger.warning("Failed to delete S3 object '%s': %s", file_ref, err)
            return False

class DatabaseStorageProvider(StorageProvider):
    """
    Stores files in the Database (Postgres BYTEA or SQLite BLOB).
    Suitable for PAAS deployments like Render with isolated filesystems (no shared disks).
    """
    def __init__(self):
        # Local cache for processing tools (fastexcel, polars)
        self.local_cache_dir = Path("temp_cache")
        self.local_cache_dir.mkdir(parents=True, exist_ok=True)

    def save_upload(self, file_obj: BinaryIO, filename: str) -> str:
        from app.db import get_db_connection
        from app.core.config import settings as _settings
        
        ext = _upload_suffix(filename)
        unique_name = f"{uuid.uuid4()}{ext}"
        
        # Read the file into memory (FastAPI has already enforced size limits)
        file_obj.seek(0)
        raw_data = file_obj.read()
        
        # PostgreSQL BYTEA requires psycopg2.Binary() wrapping
        if _settings.DATABASE_URL:
            try:
                import psycopg2
                data = psycopg2.Binary(raw_data)
            except ImportError:
                data = raw_data
        else:
            data = raw_data
        
        with get_db_connection() as conn:
            conn.execute(
                "INSERT INTO file_store (file_ref, data) VALUES (?, ?)",
                (unique_name, data)
            )
            conn.commit()
            
        return unique_name

    def get_absolute_path(self, file_ref: str) -> str:
        from app.db import get_db_connection
        if not file_ref or not isinstance(file_ref, str) or not file_ref.strip() or "\x00" in file_ref:
            raise ValueError(f"Invalid database file reference: {file_ref!r}")
        safe_name = Path(file_ref).name
        if not safe_name or safe_name in (".", ".."):
            raise ValueError(f"Invalid database file reference: {file_ref!r}")

        local_path = self.local_cache_dir / safe_name

        if not local_path.exists():
            with get_db_connection() as conn:
                cursor = conn.execute(
                    "SELECT data FROM file_store WHERE file_ref = ?",
                    (file_ref,),
                )
                row = cursor.fetchone()

                if not row:
                    raise FileNotFoundError(f"File {file_ref} not found in database storage")

                if isinstance(row, dict):
                    data = row["data"]
                elif hasattr(row, "keys"):
                    data = row["data"]
                else:
                    data = row[0]

                fd, tmp_path = mkstemp(dir=str(self.local_cache_dir), prefix=".tmp_db_")
                try:
                    with os.fdopen(fd, "wb") as f:
                        f.write(bytes(data))
                    os.replace(tmp_path, local_path)
                except Exception:
                    if os.path.exists(tmp_path):
                        try:
                            os.remove(tmp_path)
                        except Exception:
                            pass
                    raise

        return str(local_path.absolute())

    def delete(self, file_ref: str) -> bool:
        from app.db import get_db_connection
        # Delete from local cache
        safe_name = Path(file_ref or "").name
        if safe_name and safe_name not in (".", ".."):
            local_path = self.local_cache_dir / safe_name
            if local_path.exists():
                try:
                    local_path.unlink()
                except Exception as cache_err:
                    logger.warning("Failed to remove DB temp_cache file '%s': %s", safe_name, cache_err)

        # Delete from DB
        try:
            with get_db_connection() as conn:
                conn.execute("DELETE FROM file_store WHERE file_ref = ?", (file_ref,))
                conn.commit()
            return True
        except Exception as err:
            logger.warning("Failed to delete file '%s' from database storage: %s", file_ref, err)
            return False

    def purge_stale_files(self, max_age_seconds: int = 86400) -> int:
        """
        Purge expired local cache files and orphaned database file_store blobs
        no longer referenced by any active or completed job.
        """
        from datetime import datetime, timedelta
        import json
        from app.db import get_db_connection

        now = time.time()
        removed = 0

        # 1. Clean expired local cache copies (re-fetched on demand from DB)
        try:
            if self.local_cache_dir.exists():
                for item in self.local_cache_dir.iterdir():
                    if item.is_file() and (now - item.stat().st_mtime) > max_age_seconds:
                        try:
                            item.unlink(missing_ok=True)
                            removed += 1
                        except Exception as err:
                            logger.warning("Failed to purge DB temp_cache file '%s': %s", item.name, err)
        except Exception as err:
            logger.warning("Error scanning DB temp_cache dir: %s", err)

        # 2. Prune orphaned file_store rows older than max_age_seconds not referenced by live jobs
        try:
            cutoff_dt = datetime.utcnow() - timedelta(seconds=max_age_seconds)
            cutoff_val: object = cutoff_dt if settings.DATABASE_URL else cutoff_dt.strftime("%Y-%m-%d %H:%M:%S")
            protected_refs = set()
            with get_db_connection() as conn:
                job_rows = conn.execute(
                    "SELECT result_path, report_path FROM jobs WHERE status IN ('pending', 'processing', 'waiting_for_user', 'completed')"
                ).fetchall()
                for row in job_rows:
                    res_ref = row["result_path"] if hasattr(row, "keys") else row[0]
                    rep_path = row["report_path"] if hasattr(row, "keys") else row[1]
                    if res_ref:
                        protected_refs.add(res_ref)
                        try:
                            res_cursor = conn.execute("SELECT data FROM file_store WHERE file_ref = ?", (res_ref,))
                            blob_row = res_cursor.fetchone()
                            if blob_row:
                                raw_blob = blob_row["data"] if hasattr(blob_row, "keys") else blob_row[0]
                                payload = json.loads(bytes(raw_blob).decode("utf-8"))
                                if isinstance(payload, dict):
                                    for key in (
                                        "_file_ref", "file_ref", "cleaned_file_ref", "normalized_file_ref",
                                        "graph_file_ref", "report_file_ref", "raw_file_ref", "vector_file_ref",
                                    ):
                                        val = payload.get(key)
                                        if isinstance(val, str) and val:
                                            protected_refs.add(val)
                        except Exception:
                            pass
                    if rep_path and isinstance(rep_path, str):
                        protected_refs.add(rep_path)

                stale_rows = conn.execute(
                    "SELECT file_ref FROM file_store WHERE created_at < ?",
                    (cutoff_val,),
                ).fetchall()
                stale_refs = [
                    (r["file_ref"] if hasattr(r, "keys") else r[0])
                    for r in stale_rows
                ]
                orphan_refs = [ref for ref in stale_refs if ref and ref not in protected_refs]
                for ref in orphan_refs:
                    conn.execute("DELETE FROM file_store WHERE file_ref = ?", (ref,))
                    removed += 1
                if orphan_refs:
                    conn.commit()
                    logger.info("Purged %d orphaned file_store blob(s) (> %ss).", len(orphan_refs), max_age_seconds)
        except Exception as err:
            logger.warning("DatabaseStorageProvider.purge_stale_files skipped DB cleanup: %s", err)

        return removed

def get_storage_provider() -> StorageProvider:
    """
    Factory Method: Delegates to app.core.factories.storage.StorageProviderFactory.
    """
    from app.core.factories.storage import StorageProviderFactory

    return StorageProviderFactory.create_provider()
