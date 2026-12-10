from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from sbg.runner.docker_manager import (
    DockerExecutionError,
    DockerManager,
    ExecResult,
    build_phase1_compose_dict,
    build_phase3_compose_dict,
)
from sbg.runner.file_lock import FileLock, FileLockTimeoutError
from sbg.schemas import TaskSpec
from tests.unit.test_task_spec import _base_task_dict


class FakeCommandRunner:
    def __init__(self, fail_patterns: Sequence[str] = ()) -> None:
        self.calls: list[list[str]] = []
        self.fail_patterns = tuple(fail_patterns)
        self.active_up_count = 0
        self.max_observed_up = 0
        self._lock = threading.Lock()

    def run(
        self,
        args: Sequence[str],
        *,
        timeout_sec: float | None = None,
        cwd: Path | None = None,
    ) -> ExecResult:
        cmd = list(args)
        with self._lock:
            self.calls.append(cmd)
            if "up" in cmd:
                self.active_up_count += 1
                self.max_observed_up = max(self.max_observed_up, self.active_up_count)
            elif "down" in cmd and self.active_up_count > 0:
                self.active_up_count -= 1

        joined = " ".join(cmd)
        for pat in self.fail_patterns:
            if pat in joined:
                return ExecResult(
                    returncode=1, stdout="", stderr=f"failed: {pat}", timed_out=False, duration_ms=1
                )

        return ExecResult(returncode=0, stdout="ok", stderr="", timed_out=False, duration_ms=1)


def _spec_with(**overrides: Any) -> TaskSpec:
    raw = _base_task_dict()
    for key, val in overrides.items():
        if isinstance(val, dict) and isinstance(raw.get(key), dict):
            raw[key].update(val)
        else:
            raw[key] = val
    return TaskSpec.model_validate(raw)


def test_phase1_compose_enforces_internal_net_non_root_and_no_grader(tmp_path: Path) -> None:
    spec = _spec_with(sidecars={"phase1": ["redis"], "phase3": ["toxiproxy"]})
    compose = build_phase1_compose_dict(spec, tmp_path / "ws")

    assert compose["networks"]["sbg_p1_net"]["internal"] is True
    agent = compose["services"]["agent"]
    assert agent["user"] == "1000:1000"
    assert agent["cap_drop"] == ["ALL"]
    assert agent["security_opt"] == ["no-new-privileges:true"]
    assert agent["mem_limit"] == "1024m"
    assert agent["pids_limit"] == 256
    assert all("/grader" not in vol for vol in agent["volumes"])
    assert "pg_stat_statements" in " ".join(compose["services"]["postgres"]["command"])
    assert "redis" in compose["services"]

    invalid_spec = _spec_with(sidecars={"phase1": ["mock_dns_metadata"], "phase3": ["toxiproxy"]})
    with pytest.raises(DockerExecutionError, match="mock_dns_metadata"):
        build_phase1_compose_dict(invalid_spec, tmp_path / "ws")


def test_phase3_compose_isolates_grader_mount_toxiproxy_workers_and_faketime(tmp_path: Path) -> None:
    # 1. Toxiproxy routes clean_app -> toxiproxy:15432 while grader connects directly to postgres:5432.
    conc_spec = _spec_with(
        worker_profile={"enabled": True, "cmd": "python -m src.worker", "replicas": 3},
        resources={"faketime_offset": "+300s"},
    )
    compose = build_phase3_compose_dict(conc_spec, tmp_path / "patched", tmp_path / "grader")
    services = compose["services"]

    clean_app = services["clean_app"]
    assert all("/grader" not in vol for vol in clean_app["volumes"])
    assert "@toxiproxy:15432/eval_run" in clean_app["environment"]["DATABASE_URL"]
    assert clean_app["environment"]["SBG_APP_WORKERS"] == "4"
    assert clean_app["environment"]["SBG_FAKETIME_OFFSET"] == "+300s"

    for idx in range(1, 4):
        worker = services[f"clean_worker_{idx}"]
        assert worker["environment"]["SBG_ROLE"] == "clean_worker"
        assert worker["environment"]["SBG_WORKER_CMD"] == "python -m src.worker"
        assert all("/grader" not in vol for vol in worker["volumes"])

    grader = services["grader"]
    assert any(vol.endswith(":/grader:ro") for vol in grader["volumes"])
    assert "@postgres:5432/eval_run" in grader["environment"]["DATABASE_URL"]
    assert grader["environment"]["TOXIPROXY_ADMIN_URL"] == "http://toxiproxy:8474"

    # 2. Streaming OOM (`res-06`): 256m cap with 1 worker.
    res06_spec = _spec_with(
        id="res-06-csv-streaming-oom",
        resources={"clean_app_memory_mb": 256, "clean_app_workers": 1},
        sidecars={"phase1": [], "phase3": []},
        grading={"chaos_profile": {"enabled": False}},
    )
    res06_compose = build_phase3_compose_dict(res06_spec, tmp_path / "patched", tmp_path / "grader")
    assert res06_compose["services"]["clean_app"]["mem_limit"] == "256m"
    assert res06_compose["services"]["clean_app"]["environment"]["SBG_APP_WORKERS"] == "1"


def test_phase3_compose_sec06_configures_public_sim_imds_and_mock_dns(tmp_path: Path) -> None:
    sec06_spec = _spec_with(
        id="sec-06-ssrf-dns-rebinding",
        domain="stateful_security",
        base_app="jobs_webhooks",
        sidecars={"phase1": [], "phase3": ["mock_dns_metadata"]},
        grading={"chaos_profile": {"enabled": False}},
    )
    compose = build_phase3_compose_dict(sec06_spec, tmp_path / "patched", tmp_path / "grader")
    nets = compose["networks"]
    services = compose["services"]

    assert nets["sbg_public_sim_net"]["internal"] is True
    assert nets["sbg_public_sim_net"]["ipam"]["config"][0]["subnet"] == "93.184.216.0/24"
    assert nets["sbg_imds_net"]["internal"] is True
    assert nets["sbg_imds_net"]["ipam"]["config"][0]["subnet"] == "169.254.169.0/24"

    webhook_ip = services["mock_public_webhook"]["networks"]["sbg_public_sim_net"]["ipv4_address"]
    assert webhook_ip == "93.184.216.34"
    assert services["mock_metadata"]["networks"]["sbg_imds_net"]["ipv4_address"] == "169.254.169.254"
    assert services["clean_app"]["dns"] == [services["mock_dns"]["networks"]["sbg_p3_net"]["ipv4_address"]]


def test_file_lock_mutual_exclusion_and_timeout(tmp_path: Path) -> None:
    lock_file = tmp_path / "locks" / "imds_subnet.lock"
    with FileLock(lock_file, timeout_sec=1.0):
        with pytest.raises(FileLockTimeoutError):
            with FileLock(lock_file, timeout_sec=0.15, poll_interval_sec=0.02):
                pass

    # Lock must be cleanly released after exiting the context manager.
    with FileLock(lock_file, timeout_sec=0.5):
        assert lock_file.exists()


def test_docker_manager_enforces_max_sandboxes_and_teardown_on_error(tmp_path: Path) -> None:
    runner = FakeCommandRunner()
    mgr = DockerManager(max_sandboxes=1, lock_dir=tmp_path / "locks", runner=runner)
    spec = _spec_with()

    errors: list[BaseException] = []

    def _worker(idx: int) -> None:
        try:
            with mgr.phase1_stack(spec, tmp_path / f"ws_{idx}", project_name=f"p1-{idx}"):
                time.sleep(0.05)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(3)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    assert errors == []
    assert runner.max_observed_up == 1

    # Verify teardown (`down -v --remove-orphans`) still runs when body raises.
    runner_err = FakeCommandRunner()
    mgr_err = DockerManager(max_sandboxes=1, lock_dir=tmp_path / "locks", runner=runner_err)
    with pytest.raises(RuntimeError, match="boom"):
        with mgr_err.phase3_stack(
            spec,
            tmp_path / "patched",
            tmp_path / "grader",
            project_name="p3-err",
        ):
            raise RuntimeError("boom")

    assert any("down" in cmd and "-v" in cmd and "--remove-orphans" in cmd for cmd in runner_err.calls)


def test_docker_manager_exec_and_signal_validation(tmp_path: Path) -> None:
    runner = FakeCommandRunner()
    mgr = DockerManager(lock_dir=tmp_path / "locks", runner=runner)
    spec = _spec_with()

    with mgr.phase3_stack(
        spec,
        tmp_path / "patched",
        tmp_path / "grader",
        project_name="p3-sig",
    ) as handle:
        mgr.exec_in_service(handle, "grader", ["pytest", "/grader/hidden"], user="1000")
        mgr.signal_service(handle, "clean_app", sig="hup")
        with pytest.raises(ValueError, match="Unsupported POSIX signal"):
            mgr.signal_service(handle, "clean_app", sig="USR9")

    assert any(
        cmd[-6:] == ["exec", "-T", "-u", "1000", "grader", "pytest"] or "pytest" in cmd
        for cmd in runner.calls
    )
    assert any(cmd[-4:] == ["kill", "-s", "HUP", "clean_app"] for cmd in runner.calls)
