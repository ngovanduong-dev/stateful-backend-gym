from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from sbg.runner.db_reset import (
    DbResetError,
    PoolRecycleTimeoutError,
    PostgresResetManager,
    build_create_from_template_sql,
    build_drop_db_sql,
    build_terminate_sql,
    validate_pg_identifier,
)
from sbg.runner.docker_manager import ComposeStackHandle, DockerManager, ExecResult
from sbg.schemas import DbResetStrategy, TaskSpec
from tests.unit.test_task_spec import _base_task_dict


class ScriptedDockerRunner:
    def __init__(self, *, fail_psql_on: str | None = None, health_failures_before_ok: int = 0) -> None:
        self.calls: list[list[str]] = []
        self.fail_psql_on = fail_psql_on
        self.remaining_health_failures = health_failures_before_ok

    def run(
        self,
        args: Sequence[str],
        *,
        timeout_sec: float | None = None,
        cwd: Path | None = None,
    ) -> ExecResult:
        cmd = list(args)
        self.calls.append(cmd)
        joined = " ".join(cmd)

        if self.fail_psql_on and self.fail_psql_on in joined:
            return ExecResult(
                returncode=1, stdout="", stderr="SQLSTATE 55006", timed_out=False, duration_ms=2
            )

        if "urllib.request.urlopen" in joined:
            if self.remaining_health_failures > 0:
                self.remaining_health_failures -= 1
                return ExecResult(
                    returncode=1, stdout="", stderr="ConnectionRefusedError", timed_out=False, duration_ms=1
                )
            return ExecResult(returncode=0, stdout="", stderr="", timed_out=False, duration_ms=1)

        return ExecResult(returncode=0, stdout="OK", stderr="", timed_out=False, duration_ms=1)


def _spec_for_reset(*, strategy: str = "wal_log", workers: bool = False) -> TaskSpec:
    raw: dict[str, Any] = _base_task_dict()
    raw["database"]["reset_strategy"] = strategy
    if workers:
        raw["worker_profile"] = {"enabled": True, "cmd": "python -m src.worker", "replicas": 3}
    return TaskSpec.model_validate(raw)


def test_pg_identifier_and_ddl_builders_reject_injection_and_select_strategy() -> None:
    assert validate_pg_identifier("eval_run") == "eval_run"
    assert validate_pg_identifier("post_migration_template") == "post_migration_template"

    for bad in ("", "EVAL_RUN", "eval_run; DROP TABLE x;", "../db", "1starts_digit"):
        with pytest.raises(ValueError, match="Invalid PostgreSQL identifier"):
            validate_pg_identifier(bad)

    assert "pg_terminate_backend(pid)" in build_terminate_sql("eval_run")
    assert build_drop_db_sql("eval_run") == "DROP DATABASE IF EXISTS eval_run WITH (FORCE);"
    assert (
        build_create_from_template_sql("eval_run", "post_migration_template", DbResetStrategy.WAL_LOG)
        == "CREATE DATABASE eval_run WITH TEMPLATE post_migration_template STRATEGY = WAL_LOG;"
    )
    assert (
        build_create_from_template_sql("eval_run", "post_migration_template", DbResetStrategy.FILE_COPY)
        == "CREATE DATABASE eval_run WITH TEMPLATE post_migration_template STRATEGY = FILE_COPY;"
    )


def test_reset_round_executes_exact_6_round_sequence_with_sighup_and_workers(tmp_path: Path) -> None:
    runner = ScriptedDockerRunner(health_failures_before_ok=1)
    mgr = DockerManager(lock_dir=tmp_path / "locks", runner=runner)
    reset_mgr = PostgresResetManager(mgr)
    handle = ComposeStackHandle(
        project_name="p3-test",
        compose_file=tmp_path / "compose.yaml",
        phase="phase3",
        uses_imds_subnet=False,
    )
    spec = _spec_for_reset(strategy="file_copy", workers=True)

    # Simulate Hidden Functional + 5 Chaos rounds sequentially.
    for _round in range(6):
        metrics = reset_mgr.reset_round_and_recycle_workers(handle, spec, reset_stats=True)
        assert metrics.strategy == DbResetStrategy.FILE_COPY
        assert metrics.total_ms >= metrics.db_reset_ms

    # Inspect the first round's exact command progression.
    first_round_cmds = [" ".join(c) for c in runner.calls[:9]]
    assert "pg_terminate_backend" in first_round_cmds[0]
    assert "DROP DATABASE IF EXISTS eval_run WITH (FORCE);" in first_round_cmds[1]
    assert "STRATEGY = FILE_COPY;" in first_round_cmds[2]
    assert "kill -s HUP clean_app" in first_round_cmds[3]
    assert "restart clean_worker_1" in first_round_cmds[4]
    assert "restart clean_worker_2" in first_round_cmds[5]
    assert "restart clean_worker_3" in first_round_cmds[6]
    assert "urllib.request.urlopen" in first_round_cmds[7]
    assert "urllib.request.urlopen" in first_round_cmds[8]
    assert "pg_stat_statements_reset()" in " ".join(runner.calls[9])


def test_reset_raises_on_psql_failure_or_healthcheck_timeout(tmp_path: Path) -> None:
    runner_sql_err = ScriptedDockerRunner(fail_psql_on="DROP DATABASE")
    mgr_sql_err = DockerManager(lock_dir=tmp_path / "locks", runner=runner_sql_err)
    reset_err = PostgresResetManager(mgr_sql_err)
    handle = ComposeStackHandle(
        project_name="p3-err",
        compose_file=tmp_path / "compose.yaml",
        phase="phase3",
        uses_imds_subnet=False,
    )
    with pytest.raises(DbResetError, match="SQLSTATE 55006"):
        reset_err.reset_round_and_recycle_workers(handle, _spec_for_reset())

    runner_timeout = ScriptedDockerRunner(health_failures_before_ok=999)
    mgr_timeout = DockerManager(lock_dir=tmp_path / "locks", runner=runner_timeout)
    reset_timeout = PostgresResetManager(mgr_timeout)
    with pytest.raises(PoolRecycleTimeoutError, match="did not return 200"):
        reset_timeout.reset_round_and_recycle_workers(
            handle,
            _spec_for_reset(),
            ready_timeout_sec=0.05,
        )
