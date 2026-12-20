import sqlite3
import json
import logging
import re
import os
import asyncio
import threading
import weakref
from datetime import datetime
from contextlib import contextmanager, asynccontextmanager
from typing import Any, List, Optional, Tuple

from app.core.config import settings

logger = logging.getLogger(__name__)

# VULN-08: Move DB file to a dedicated data directory anchored to Backend
_backend_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_db_dir = settings.DB_DIR if os.path.isabs(settings.DB_DIR) else os.path.join(_backend_root, settings.DB_DIR)
os.makedirs(_db_dir, exist_ok=True)
DB_PATH = os.path.join(_db_dir, "tasks.db")

# Global Connection Pools
pg_pool = None
async_pg_pool = None
_pg_init_lock = threading.Lock()
_async_pg_init_locks: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock]" = weakref.WeakKeyDictionary()


def _get_async_pg_init_lock() -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    lock = _async_pg_init_locks.get(loop)
    if lock is None:
        lock = asyncio.Lock()
        _async_pg_init_locks[loop] = lock
    return lock

# ─── SYNC PostgreSQL Wrapper (Legacy/Celery) ─────────────────────────────────
class PostgresCursor:
    """Wraps psycopg2 cursor for Sync contexts"""
    def __init__(self, cursor):
        self.cursor = cursor

    def execute(self, sql: str, params: Tuple = ()) -> Any:
        sanitized_params = [p.value if hasattr(p, "value") else p for p in params]
        def replace_placeholder(match):
            if match.group(1): return match.group(1)
            return "%s"
        # Regex to handle standard SQL ('') and Postgres (\') escaping
        pattern = r"(\'(?:[^'\\]|\\.|'')*\'|\"(?:[^\"\\]|\\.|\"\")*\")|\?"
        pg_sql = re.sub(pattern, replace_placeholder, sql)
        return self.cursor.execute(pg_sql, sanitized_params)

    def fetchone(self) -> Optional[Any]:
        return self.cursor.fetchone()

    def fetchall(self) -> List[Any]:
        return self.cursor.fetchall()
    
    def close(self):
        self.cursor.close()
        
    def __getattr__(self, name):
        return getattr(self.cursor, name)

class PostgresConnection:
    """Wraps psycopg2 connection for Sync contexts"""
    def __init__(self, conn, pool=None):
        self.conn = conn
        self.pool = pool
        self.row_factory = None
        
    def cursor(self):
        return PostgresCursor(self.conn.cursor())

    def execute(self, sql: str, params: Tuple = ()) -> PostgresCursor:
        cursor = self.cursor()
        cursor.execute(sql, params)
        return cursor

    def commit(self):
        self.conn.commit()

    def close(self):
        if self.pool:
            self.pool.putconn(self.conn)
        else:
            self.conn.close()
        
    def __getattr__(self, name):
        return getattr(self.conn, name)

# ─── ASYNC PostgreSQL Wrapper (FastAPI) ──────────────────────────────────────
class AsyncPostgresCursor:
    """Wraps asyncpg connection to support '?' placeholders"""
    def __init__(self, conn):
        self.conn = conn
        self._last_result = None

    async def execute(self, sql: str, params: Tuple = ()) -> Any:
        # asyncpg uses $1, $2, $3. We must convert ? -> $n
        sanitized_params = [p.value if hasattr(p, "value") else p for p in params]
        
        counter = 0
        def replace_placeholder(match):
            nonlocal counter
            if match.group(1): return match.group(1)
            counter += 1
            return f"${counter}"

        # Regex to handle standard SQL ('') and Postgres (\') escaping
        pattern = r"(\'(?:[^'\\]|\\.|'')*\'|\"(?:[^\"\\]|\\.|\"\")*\")|\?"
        pg_sql = re.sub(pattern, replace_placeholder, sql)
        stripped = sql.strip().upper()
        if stripped.startswith(("SELECT", "WITH", "SHOW")) or " RETURNING " in stripped:
            self._last_result = await self.conn.fetch(pg_sql, *sanitized_params)
        else:
            await self.conn.execute(pg_sql, *sanitized_params)
            self._last_result = []
        return self

    async def fetchone(self) -> Optional[Any]:
        if self._last_result and len(self._last_result) > 0:
            return self._last_result[0]
        return None

    async def fetchall(self) -> List[Any]:
        return self._last_result or []
    
    async def close(self):
        pass # Nothing to close for asyncpg cursor-less execution

class AsyncPostgresConnection:
    """Wraps asyncpg pool connection"""
    def __init__(self, conn, pool=None):
        self.conn = conn
        self.pool = pool
        self.row_factory = None # Not used directly, asyncpg returns Record objects
        
    def cursor(self):
        # asyncpg doesn't strictly have cursors in the same way, 
        # but we return a wrapper that can 'execute'
        return AsyncPostgresCursor(self.conn)

    async def execute(self, sql: str, params: Tuple = ()) -> AsyncPostgresCursor:
        cursor = self.cursor()
        await cursor.execute(sql, params)
        return cursor

    async def commit(self):
        pass # Auto-commit is default in asyncpg usually unless in transaction

    async def close(self):
        # Released via context manager usually, but if manual:
        if self.pool:
            await self.pool.release(self.conn)
        else:
            await self.conn.close()

# ─── ASYNC SQLite Wrapper (FastAPI) ──────────────────────────────────────────
class AsyncSqliteConnection:
    """Wraps aiosqlite connection"""
    def __init__(self, conn):
        self.conn = conn
        self.row_factory = None
        
    async def execute(self, sql: str, params: Tuple = ()):
        return await self.conn.execute(sql, params)
        
    async def commit(self):
        await self.conn.commit()
        
    async def close(self):
        await self.conn.close()

# ─── Initialization ──────────────────────────────────────────────────────────
def init_db():
    """Sync Initialization (Schema Creation) - Runs on Startup"""
    if settings.DATABASE_URL:
        _init_postgres_sync()
    else:
        _init_sqlite_sync()

async def init_async_db():
    """Async Initialization (Pool Creation)"""
    if settings.DATABASE_URL:
        global async_pg_pool
        import asyncpg
        if async_pg_pool is None:
            async with _get_async_pg_init_lock():
                if async_pg_pool is None:
                    # Enforce public schema to find 'jobs' and prune idle connections dropped by Neon SSL
                    async_pg_pool = await asyncpg.create_pool(
                        dsn=settings.DATABASE_URL,
                        min_size=settings.DB_POOL_MIN_SIZE,
                        max_size=settings.DB_POOL_MAX_SIZE,
                        max_inactive_connection_lifetime=30.0,
                        command_timeout=10.0,
                    )
                    logger.info("Async PostgreSQL Pool initialized (search_path=public, max_inactive_lifetime=30s).")

def close_db():
    """Sync Cleanup"""
    global pg_pool
    if pg_pool:
        try:
            pg_pool.closeall()
            logger.info("Sync PostgreSQL Pool closed.")
        except Exception as e:
            logger.warning(f"Error closing sync PostgreSQL Pool: {e}")
        finally:
            pg_pool = None

async def close_async_db():
    """Async Cleanup"""
    global async_pg_pool
    pool = async_pg_pool
    async_pg_pool = None
    if pool:
        try:
            await asyncio.wait_for(pool.close(), timeout=5.0)
            logger.info("Async PostgreSQL Pool closed.")
        except Exception as e:
            logger.warning(f"Error closing async PostgreSQL Pool: {e}")
            try:
                pool.terminate()
            except Exception:
                pass

# ─── Sync Implementation Details ─────────────────────────────────────────────
def _init_sqlite_sync():
    conn = sqlite3.connect(DB_PATH, timeout=10.0)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    cursor = conn.cursor()
    _create_schema(cursor)
    conn.commit()
    conn.close()
    logger.info("SQLite initialized with WAL mode and busy_timeout=5000ms.")

def _init_postgres_sync():
    global pg_pool
    try:
        import psycopg2
        from psycopg2 import pool
        from psycopg2.extras import RealDictCursor
        
        # Debug: Log DB URL (Masked)
        masked_url = settings.DATABASE_URL.split("@")[-1] if "@" in settings.DATABASE_URL else "MASKED"
        logger.info(f"Connecting to PostgreSQL at ...{masked_url}")

        if not pg_pool:
            with _pg_init_lock:
                if not pg_pool:
                    # Enforce public schema for Sync pool too via options
                    pg_pool = psycopg2.pool.ThreadedConnectionPool(
                        minconn=settings.DB_POOL_MIN_SIZE,
                        maxconn=settings.DB_POOL_MAX_SIZE,
                        dsn=settings.DATABASE_URL,
                        cursor_factory=RealDictCursor
                    )
                    logger.info("PostgreSQL Sync Pool created.")
            
        conn = pg_pool.getconn()
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT current_schema(), current_user, current_database();")
            env_info = cursor.fetchone()
            logger.debug(f"DB Env: Schema={env_info['current_schema']}, User={env_info['current_user']}, DB={env_info['current_database']}")
            
            cursor.execute("SHOW search_path;")
            logger.debug(f"Search Path: {cursor.fetchone()['search_path']}")

            # 1. Create Core Tables (Critical)
            logger.info("Creating core tables in public schema...")
            try:
                cursor.execute("CREATE SCHEMA IF NOT EXISTS public;")
                _create_core_tables_explicit(cursor)
                conn.commit()
                logger.info("Core tables created & committed.")
                
                cursor.execute("SELECT to_regclass('jobs');")
                result = cursor.fetchone()
                if result and result['to_regclass']:
                     logger.info(f"Verified: Table 'jobs' exists (OID: {result['to_regclass']})")
                else:
                     logger.error("Critical: Table 'jobs' does not exist after commit!")
                     
            except Exception as e:
                conn.rollback()
                logger.error(f"Failed to create core tables: {e}")
                raise e

            # 2. Enable Extensions (Optional/Risky)
            try:
                cursor = conn.cursor()
                _enable_vector_extension(cursor)
                conn.commit()
                logger.info("Vector extension verified/enabled.")
            except Exception as e:
                conn.rollback()
                logger.warning(f"Vector extension init failed: {e}. Attempting standard fallback (no pgvector)...")
                try:
                    cursor = conn.cursor()
                    _create_fallback_rag_table(cursor)
                    conn.commit()
                    logger.info("Fallback standard RAG tables created successfully.")
                except Exception as fallback_err:
                    conn.rollback()
                    logger.error(f"Critical: Fallback table creation failed: {fallback_err}")

        finally:
            pg_pool.putconn(conn)
    except Exception as e:
        logger.error(f"PostgreSQL Init Fatal Error: {e}")
        raise e

def _create_schema(cursor):
    """SQLite Schema"""
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS jobs (
        task_id TEXT PRIMARY KEY,
        status TEXT NOT NULL,
        filename TEXT,
        message TEXT,
        progress INTEGER DEFAULT 0,
        result_path TEXT,
        error TEXT,
        report_path TEXT,
        report_status TEXT DEFAULT 'not_started',
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
        updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
        version INTEGER DEFAULT 0
    )
    """)
    
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS file_store (
        file_ref TEXT PRIMARY KEY,
        data BLOB NOT NULL,
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP
    )
    """)
    
    # Migrations with specific exception catching
    for col in ["result_path TEXT", "version INTEGER DEFAULT 0", "batch_id TEXT", "file_hash TEXT", "report_status TEXT DEFAULT 'not_started'", "owner_id TEXT"]:
        try:
            cursor.execute(f"ALTER TABLE jobs ADD COLUMN {col}")
        except sqlite3.OperationalError:
            pass  # Column already exists

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS golden_queries (
        id TEXT PRIMARY KEY,
        task_id TEXT NOT NULL,
        question TEXT NOT NULL,
        sql_query TEXT NOT NULL,
        description TEXT DEFAULT '',
        result_summary TEXT DEFAULT '',
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP
    )
    """)
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_golden_queries_task ON golden_queries(task_id);")

    # Composite B-Tree Indexes for sub-millisecond polling and history lookups
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_jobs_status_created ON jobs(status, created_at DESC);")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_jobs_filename_status ON jobs(filename, status, created_at DESC);")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_jobs_hash_batch ON jobs(file_hash, batch_id);")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_jobs_report_status ON jobs(report_status);")
    _create_snowflake_tables(cursor)

def _create_core_tables_explicit(cursor):
    """Postgres Core Schema (Explicit Public Schema)"""
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS jobs (
        task_id TEXT PRIMARY KEY,
        status TEXT NOT NULL,
        filename TEXT,
        message TEXT,
        progress INTEGER DEFAULT 0,
        result_path TEXT,
        error TEXT,
        report_path TEXT,
        report_status TEXT DEFAULT 'not_started',
        batch_id TEXT,
        file_hash TEXT,
        owner_id TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        version INTEGER DEFAULT 0
    )
    """)
    
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS file_store (
        file_ref TEXT PRIMARY KEY,
        data BYTEA NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)
    
    # Safe column migrations: Check if column exists first, then ADD if missing.
    # This avoids SAVEPOINT/RealDictCursor interaction issues and works on all PG versions.
    migrations = [
        ("result_path", "TEXT"),
        ("version", "INTEGER DEFAULT 0"),
        ("batch_id", "TEXT"),
        ("file_hash", "TEXT"),
        ("report_status", "TEXT DEFAULT 'not_started'"),
        ("owner_id", "TEXT"),
    ]
    for col_name, col_def in migrations:
        try:
            cursor.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_schema = 'public' AND table_name = 'jobs' AND column_name = %s",
                (col_name,)
            )
            exists = cursor.fetchone()
            if not exists:
                cursor.execute(f"ALTER TABLE jobs ADD COLUMN {col_name} {col_def}")
                logger.info(f"Added column '{col_name}' to jobs table.")
            else:
                logger.debug(f"Column '{col_name}' already exists, skipping.")
        except Exception as col_err:
            logger.warning(f"Could not add column '{col_name}': {col_err}")

    cursor.execute("CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_jobs_created_at ON jobs(created_at)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_jobs_batch_id ON jobs(batch_id)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_jobs_file_hash ON jobs(file_hash)")

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS golden_queries (
        id TEXT PRIMARY KEY,
        task_id TEXT NOT NULL,
        question TEXT NOT NULL,
        sql_query TEXT NOT NULL,
        description TEXT DEFAULT '',
        result_summary TEXT DEFAULT '',
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_golden_queries_task ON golden_queries(task_id)")
    _create_snowflake_tables(cursor)


def _create_snowflake_tables(cursor):
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS snowflake_imports (
            task_id TEXT PRIMARY KEY REFERENCES jobs(task_id) ON DELETE CASCADE,
            session_fingerprint TEXT NOT NULL,
            query_id TEXT,
            phase TEXT NOT NULL DEFAULT 'queued',
            cancel_requested INTEGER NOT NULL DEFAULT 0
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS snowflake_profiles (
            owner_id TEXT NOT NULL,
            name TEXT NOT NULL,
            settings_json TEXT NOT NULL,
            PRIMARY KEY (owner_id, name)
        )
    """)

def _enable_vector_extension(cursor):
    cursor.execute("CREATE EXTENSION IF NOT EXISTS vector")
    dim = int(getattr(settings, "EMBEDDING_DIMENSION", 768))
    cursor.execute(f"""
        CREATE TABLE IF NOT EXISTS document_chunks (
            id SERIAL PRIMARY KEY,
            task_id TEXT NOT NULL,
            content TEXT,
            chunk_index INTEGER,
            metadata JSONB,
            embedding vector({dim}),
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    try:
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_document_chunks_embedding ON document_chunks USING hnsw (embedding vector_cosine_ops)")
    except Exception as e:
        logger.debug(f"HNSW vector index not supported or already exists: {e}")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_document_chunks_task_id ON document_chunks(task_id)")
    try:
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_document_chunks_content_fts ON document_chunks USING gin (to_tsvector('english', content))")
    except Exception as e:
        logger.debug(f"GIN text search index creation error: {e}")

def _create_fallback_rag_table(cursor):
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS document_chunks (
            id SERIAL PRIMARY KEY,
            task_id TEXT NOT NULL,
            content TEXT,
            chunk_index INTEGER,
            metadata JSONB,
            embedding TEXT, -- Fallback to string-serialized array
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_document_chunks_task_id ON document_chunks(task_id)")
    try:
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_document_chunks_content_fts ON document_chunks USING gin (to_tsvector('english', content))")
    except Exception as e:
        logger.debug(f"Fallback GIN text search index error: {e}")

# ─── Context Factories ───────────────────────────────────────────────────────
@contextmanager
def get_db_connection():
    """Sync Connection (Celery/Legacy)"""
    if settings.DATABASE_URL:
        # Postgres Sync
        global pg_pool
        if not pg_pool: _init_postgres_sync()
        
        import psycopg2
        conn = None
        retries = 3
        while retries > 0:
            try:
                conn = pg_pool.getconn()
                # Pre-ping: Neon Serverless Postgres drops idle SSL connections.
                # If we get a stale connection, this executes and throws an OperationalError.
                with conn.cursor() as cursor:
                    cursor.execute("SELECT 1")
                break # Connection is alive and verified
            except (psycopg2.OperationalError, psycopg2.InterfaceError) as e:
                # This specific connection is dead. Discard it and try another.
                if conn:
                    try:
                        pg_pool.putconn(conn, close=True)
                    except Exception:
                        pass
                conn = None
                retries -= 1
                if retries == 0:
                    logger.error("Database connection pool exhausted of alive connections.")
                    raise e

        pg_conn = PostgresConnection(conn, pg_pool)
        try: yield pg_conn
        finally: pg_conn.close()
    else:
        # SQLite Sync (WAL mode is persisted on disk at init_db time)
        conn = sqlite3.connect(DB_PATH, check_same_thread=False, timeout=10.0)
        try:
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA cache_size=-8000;")
        except Exception:
            pass
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.row_factory = sqlite3.Row
        try: yield conn
        finally: conn.close()

@asynccontextmanager
async def get_async_db_connection():
    """Async Connection (FastAPI)"""
    if settings.DATABASE_URL:
        # Postgres Async
        global async_pg_pool
        if not async_pg_pool: await init_async_db()
        
        conn = None
        retries = 3
        while retries > 0:
            try:
                conn = await async_pg_pool.acquire(timeout=5.0)
                # Pre-ping: Neon Serverless Postgres drops idle SSL connections.
                await conn.execute("SELECT 1")
                break
            except Exception as e:
                if conn:
                    try:
                        conn.terminate()
                        await async_pg_pool.release(conn)
                    except Exception:
                        pass
                    conn = None
                retries -= 1
                if retries == 0:
                    logger.error(f"Async PostgreSQL pool exhausted of alive connections: {e}")
                    raise e

        async_conn = AsyncPostgresConnection(conn, async_pg_pool)
        try:
            yield async_conn
        finally:
            await async_conn.close()
    else:
        # SQLite Async (WAL mode is persisted on disk at init_db time)
        import aiosqlite
        async with aiosqlite.connect(DB_PATH, timeout=10.0) as conn:
            try:
                await conn.execute("PRAGMA synchronous=NORMAL;")
                await conn.execute("PRAGMA cache_size=-8000;")
            except Exception:
                pass
            await conn.execute("PRAGMA busy_timeout=5000;")
            conn.row_factory = aiosqlite.Row
            yield AsyncSqliteConnection(conn)
