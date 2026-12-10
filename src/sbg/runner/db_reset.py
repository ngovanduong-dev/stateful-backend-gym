"""PostgreSQL 16 template database reset and Uvicorn multi-worker SIGHUP pool recycling."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

from sbg.runner.docker_manager import ComposeStackHandle, DockerExecutionError, DockerManager
from sbg.schemas.task import DbResetStrategy, TaskSpec

_PG_IDENT_RE = re.compile(r"^[a-z][a-z0-9_]{0,62}$")


class DbResetError(RuntimeError):
    """Raised when a PostgreSQL template snapshot or reset operation fails."""


class PoolRecycleTimeoutError(DbResetError):
    """Raised when `clean_app` fails to pass `/healthz` after SIGHUP worker recycling."""


@dataclass(frozen=True, slots=True)
class ResetMetrics:
    db_reset_ms: float
    recycle_ms: float
    total_ms: float
    strategy: DbResetStrategy


def validate_pg_identifier(name: str) -> str:
    """Validate lowercase PostgreSQL database identifier to block SQL injection in DDL."""
    if _PG_IDENT_RE.match(name) is None:
        raise ValueError(
            f"Invalid PostgreSQL identifier {name!r}: must match ^[a-z][a-z0-9_]{{0,62}}$."
        )
    return name


def build_terminate_sql(db_name: str) -> str:
    ident = validate_pg_identifier(db_name)
    return (
        "SELECT pg_terminate_backend(pid) "
        f"FROM pg_stat_activity WHERE datname = '{ident}' AND pid <> pg_backend_pid();"
    )


def build_drop_db_sql(db_name: str) -> str:
    ident = validate_pg_identifier(db_name)
    return f"DROP DATABASE IF EXISTS {ident} WITH (FORCE);"


def build_create_from_template_sql(
    target_db: str,
    template_db: str,
    strategy: DbResetStrategy,
) -> str:
    target = validate_pg_identifier(target_db)
    template = validate_pg_identifier(template_db)
    pg_strategy = "WAL_LOG" if strategy == DbResetStrategy.WAL_LOG else "FILE_COPY"
    return f"CREATE DATABASE {target} WITH TEMPLATE {template} STRATEGY = {pg_strategy};"


class PostgresResetManager:
    """Resets `eval_run` from `post_migration_template` and recycles all Uvicorn workers via SIGHUP."""

    def __init__(
        self,
        docker_manager: DockerManager,
        *,
        pg_service: str = "postgres",
        pg_user: str = "sbg",
        admin_db: str = "postgres",
        app_service: str = "clean_app",
        grader_service: str = "grader",
    ) -> None:
        self._docker = docker_manager
        self._pg_service = pg_service
        self._pg_user = pg_user
        self._admin_db = validate_pg_identifier(admin_db)
        self._app_service = app_service
        self._grader_service = grader_service

    def _exec_psql(
        self,
        handle: ComposeStackHandle,
        sql: str,
        *,
        database: str | None = None,
        timeout_sec: float = 30.0,
    ) -> None:
        db = validate_pg_identifier(database) if database is not None else self._admin_db
        res = self._docker.exec_in_service(
            handle,
            self._pg_service,
            ["psql", "-v", "ON_ERROR_STOP=1", "-U", self._pg_user, "-d", db, "-c", sql],
            timeout_sec=timeout_sec,
        )
        if res.timed_out:
            raise DbResetError(f"psql timed out executing SQL on {db!r}: {sql}")
        if res.returncode != 0:
            detail = (res.stderr or res.stdout).strip()
            raise DbResetError(f"psql failed on {db!r} (exit={res.returncode}): {detail}")

    def clone_database(
        self,
        handle: ComposeStackHandle,
        *,
        source_template: str,
        target_db: str,
        strategy: DbResetStrategy = DbResetStrategy.WAL_LOG,
    ) -> float:
        started = time.monotonic()
        self._exec_psql(handle, build_terminate_sql(source_template))
        self._exec_psql(handle, build_drop_db_sql(target_db))
        self._exec_psql(handle, build_create_from_template_sql(target_db, source_template, strategy))
        return (time.monotonic() - started) * 1000.0

    def snapshot_post_migration(
        self,
        handle: ComposeStackHandle,
        *,
        eval_db: str = "eval_run",
        snapshot_db: str = "post_migration_template",
        strategy: DbResetStrategy = DbResetStrategy.WAL_LOG,
    ) -> float:
        return self.clone_database(
            handle,
            source_template=eval_db,
            target_db=snapshot_db,
            strategy=strategy,
        )

    def reset_pg_stat_statements(
        self,
        handle: ComposeStackHandle,
        *,
        db_name: str = "eval_run",
    ) -> None:
        self._exec_psql(handle, "SELECT pg_stat_statements_reset();", database=db_name)

    def wait_for_app_ready(
        self,
        handle: ComposeStackHandle,
        *,
        health_url: str = "http://clean_app:8000/healthz",
        timeout_sec: float = 15.0,
        poll_interval_sec: float = 0.1,
    ) -> float:
        started = time.monotonic()
        deadline = started + timeout_sec
        probe_script = (
            "import sys, urllib.request; "
            f"resp = urllib.request.urlopen({health_url!r}, timeout=2.0); "
            "sys.exit(0 if resp.status == 200 else 1)"
        )

        last_err = ""
        while True:
            res = self._docker.exec_in_service(
                handle,
                self._grader_service,
                ["python3", "-c", probe_script],
                timeout_sec=5.0,
            )
            if not res.timed_out and res.returncode == 0:
                return (time.monotonic() - started) * 1000.0
            last_err = (res.stderr or res.stdout).strip()
            if time.monotonic() >= deadline:
                raise PoolRecycleTimeoutError(
                    f"Application health endpoint {health_url!r} did not return 200 within "
                    f"{timeout_sec:.1f}s (last error: {last_err or 'timeout'})."
                )
            time.sleep(poll_interval_sec)

    def reset_round_and_recycle_workers(
        self,
        handle: ComposeStackHandle,
        spec: TaskSpec,
        *,
        eval_db: str = "eval_run",
        snapshot_db: str = "post_migration_template",
        health_url: str = "http://clean_app:8000/healthz",
        ready_timeout_sec: float = 15.0,
        reset_stats: bool = False,
    ) -> ResetMetrics:
        started = time.monotonic()
        strategy = spec.database.reset_strategy
        db_reset_ms = self.clone_database(
            handle,
            source_template=snapshot_db,
            target_db=eval_db,
            strategy=strategy,
        )

        recycle_started = time.monotonic()
        try:
            # SIGHUP instructs the Uvicorn master process at PID 1 to recycle every child worker
            # so no worker holds stale asyncpg sockets against the dropped database (SQLSTATE 57P01).
            self._docker.signal_service(handle, self._app_service, sig="HUP")

            if spec.worker_profile.enabled:
                for replica_idx in range(1, spec.worker_profile.replicas + 1):
                    self._docker.restart_service(handle, f"clean_worker_{replica_idx}")
        except DockerExecutionError as exc:
            raise DbResetError(f"Failed recycling worker pools after DB reset: {exc}") from exc

        self.wait_for_app_ready(
            handle,
            health_url=health_url,
            timeout_sec=ready_timeout_sec,
        )
        recycle_ms = (time.monotonic() - recycle_started) * 1000.0

        if reset_stats:
            self.reset_pg_stat_statements(handle, db_name=eval_db)

        total_ms = (time.monotonic() - started) * 1000.0
        return ResetMetrics(
            db_reset_ms=db_reset_ms,
            recycle_ms=recycle_ms,
            total_ms=total_ms,
            strategy=strategy,
        )
