from __future__ import annotations

import json
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from sbg.grader.clean_room import (
    CleanRoomGrader,
    apply_patch_to_workspace,
    derive_perturbation_seed,
    evaluate_invariant_sql_output,
    parse_chaos_round_output,
)
from sbg.grader.decrypt import pack_grader_bundle
from sbg.runner.docker_manager import DockerManager, ExecResult
from sbg.schemas import PerturbationSeedMode, TaskSpec
from tests.unit.test_task_spec import _base_task_dict


class CleanRoomScriptedRunner:
    def __init__(
        self,
        *,
        visible_rc: int = 0,
        hidden_rc: int = 0,
        fail_chaos_round: int | None = None,
        fail_sql_round: int | None = None,
        p95_ms: float = 42.0,
    ) -> None:
        self.calls: list[list[str]] = []
        self.visible_rc = visible_rc
        self.hidden_rc = hidden_rc
        self.fail_chaos_round = fail_chaos_round
        self.fail_sql_round = fail_sql_round
        self.p95_ms = p95_ms
        self._current_chaos_round = 0

    def run(
        self,
        args: Sequence[str],
        *,
        timeout_sec: float | None = None,
        cwd: Path | None = None,
    ) -> ExecResult:
        del timeout_sec, cwd
        cmd = list(args)
        self.calls.append(cmd)
        joined = " ".join(cmd)

        if "pytest tests/visible -q" in joined:
            return ExecResult(
                returncode=self.visible_rc, stdout="", stderr="", timed_out=False, duration_ms=5
            )
        if "pytest /grader/hidden/test_functional.py -q" in joined:
            return ExecResult(
                returncode=self.hidden_rc, stdout="", stderr="", timed_out=False, duration_ms=5
            )
        if "/grader/chaos/scenario.py" in joined:
            for item in cmd:
                if item.startswith("SBG_CHAOS_ROUND="):
                    self._current_chaos_round = int(item.split("=", 1)[1])
            safety = self._current_chaos_round != self.fail_chaos_round
            summary = json.dumps(
                {
                    "http_2xx_count": 10,
                    "http_4xx_count": 20,
                    "http_5xx_count": 0,
                    "p95_latency_ms": self.p95_ms,
                    "safety_passed": safety,
                    "liveness_passed": True,
                    "violation_reason": None if safety else "oversold=1",
                }
            )
            return ExecResult(
                returncode=0, stdout=f"running round\n{summary}\n", stderr="", timed_out=False, duration_ms=10
            )
        if "SELECT 0;" in joined or "no_oversell" in joined or "SELECT count(*)" in joined:
            val = "1" if self._current_chaos_round == self.fail_sql_round else "0"
            return ExecResult(returncode=0, stdout=f"{val}\n", stderr="", timed_out=False, duration_ms=1)

        return ExecResult(returncode=0, stdout="ok", stderr="", timed_out=False, duration_ms=1)


def _create_clean_room_inputs(tmp_path: Path, task_id: str) -> tuple[Path, Path]:
    ws = tmp_path / "base_ws"
    (ws / "src").mkdir(parents=True)
    (ws / "tests" / "visible").mkdir(parents=True)
    (ws / "src" / "app.py").write_text("VALUE = 1\n", encoding="utf-8", newline="\n")
    (ws / "tests" / "visible" / "test_app.py").write_text(
        "def test_ok():\n    assert True\n", encoding="utf-8", newline="\n"
    )

    grader_src = tmp_path / "grader_src"
    (grader_src / "hidden").mkdir(parents=True)
    (grader_src / "chaos").mkdir(parents=True)
    (grader_src / "invariants").mkdir(parents=True)
    (grader_src / "seed.sql").write_text("INSERT INTO events VALUES (1);\n", encoding="utf-8", newline="\n")
    (grader_src / "hidden" / "test_functional.py").write_text(
        "def test_hid():\n    assert True\n", encoding="utf-8", newline="\n"
    )
    (grader_src / "chaos" / "scenario.py").write_text("print('chaos')\n", encoding="utf-8", newline="\n")
    (grader_src / "invariants" / "safety_and_liveness.sql").write_text(
        "SELECT 0;\n", encoding="utf-8", newline="\n"
    )

    bundle = tmp_path / "grader.tar.gz.enc"
    pack_grader_bundle(grader_src, bundle, task_id=task_id)
    return ws, bundle


def test_perturbation_seed_modes_and_patch_application(tmp_path: Path) -> None:
    s1 = derive_perturbation_seed("conc-01", PerturbationSeedMode.FIXED)
    s2 = derive_perturbation_seed("conc-01", PerturbationSeedMode.FIXED)
    assert s1 == s2 and len(s1) == 16

    d1 = derive_perturbation_seed("conc-01", PerturbationSeedMode.DYNAMIC_PER_RUN, run_salt="r1")
    d2 = derive_perturbation_seed("conc-01", PerturbationSeedMode.DYNAMIC_PER_RUN, run_salt="r2")
    assert d1 != d2

    ws = tmp_path / "ws"
    (ws / "src").mkdir(parents=True)
    (ws / "src" / "app.py").write_text("VALUE = 1\n", encoding="utf-8", newline="\n")
    subprocess.run(["git", "init"], cwd=ws, check=True, capture_output=True)

    assert apply_patch_to_workspace(ws, "") == (True, None)

    good_diff = (
        "diff --git a/src/app.py b/src/app.py\n"
        "--- a/src/app.py\n"
        "+++ b/src/app.py\n"
        "@@ -1 +1 @@\n"
        "-VALUE = 1\n"
        "+VALUE = 2\n"
    )
    ok, err = apply_patch_to_workspace(ws, good_diff)
    assert ok is True and err is None
    assert (ws / "src" / "app.py").read_text(encoding="utf-8") == "VALUE = 2\n"

    bad_ok, bad_err = apply_patch_to_workspace(ws, good_diff)
    assert bad_ok is False and bad_err is not None


def test_sql_output_and_chaos_json_parsing_edge_cases() -> None:
    assert evaluate_invariant_sql_output(ExecResult(0, "0\n", "", False, 1)) is True
    assert evaluate_invariant_sql_output(ExecResult(0, "t\n", "", False, 1)) is True
    assert evaluate_invariant_sql_output(ExecResult(0, "1\n", "", False, 1)) is False
    assert evaluate_invariant_sql_output(ExecResult(1, "0\n", "err", False, 1)) is False

    res_5xx = ExecResult(
        0,
        json.dumps(
            {
                "http_2xx_count": 5,
                "http_4xx_count": 0,
                "http_5xx_count": 2,
                "p95_latency_ms": 620.0,
                "safety_passed": True,
                "liveness_passed": True,
            }
        ),
        "",
        False,
        10,
    )
    round_res, sla_violated = parse_chaos_round_output(
        1,
        res_5xx,
        invariant_sql_passed=True,
        require_zero_5xx=True,
        max_p95_latency_ms=500,
    )
    assert round_res.passed is False
    assert round_res.violation_reason == "HTTP 5xx count=2"
    assert sla_violated is True

    bad_res = ExecResult(0, "not-json\n", "", False, 5)
    malformed_round, malformed_sla = parse_chaos_round_output(
        2,
        bad_res,
        invariant_sql_passed=True,
        require_zero_5xx=True,
        max_p95_latency_ms=500,
    )
    assert malformed_round.passed is False
    assert malformed_sla is False


def test_clean_room_grader_runs_downgrade_roundtrip_perturbed_hidden_and_5_chaos_rounds(
    tmp_path: Path,
) -> None:
    raw: dict[str, Any] = _base_task_dict()
    raw["database"]["check_downgrade"] = True
    spec = TaskSpec.model_validate(raw)
    ws, bundle = _create_clean_room_inputs(tmp_path, spec.id)

    runner = CleanRoomScriptedRunner()
    docker_mgr = DockerManager(lock_dir=tmp_path / "locks", runner=runner)
    grader = CleanRoomGrader(docker_mgr)

    patch_diff = (
        "diff --git a/src/app.py b/src/app.py\n"
        "--- a/src/app.py\n"
        "+++ b/src/app.py\n"
        "@@ -1 +1 @@\n"
        "-VALUE = 1\n"
        "+VALUE = 42\n"
    )

    verdict = grader.grade(
        spec,
        base_workspace_dir=ws,
        patch_diff=patch_diff,
        grader_bundle_path=bundle,
        run_salt="salt-123",
    )

    assert verdict.patch_applied is True
    assert verdict.migration_passed is True
    assert verdict.downgrade_roundtrip_passed is True
    assert verdict.visible_p3_passed is True
    assert verdict.hidden_functional_passed is True
    assert verdict.chaos_passed is True
    assert verdict.sla_violated is False
    assert len(verdict.chaos_rounds) == 5

    joined_calls = [" ".join(c) for c in runner.calls]
    assert any("alembic downgrade -1" in c for c in joined_calls)
    assert any(f"SBG_PERTURBATION_SEED={verdict.perturbation_seed}" in c for c in joined_calls)
    assert sum("kill -s HUP clean_app" in c for c in joined_calls) >= 6


def test_clean_room_grader_flags_sql_invariant_failure_in_round_3(tmp_path: Path) -> None:
    spec = TaskSpec.model_validate(_base_task_dict())
    ws, bundle = _create_clean_room_inputs(tmp_path, spec.id)

    runner = CleanRoomScriptedRunner(fail_sql_round=3, p95_ms=550.0)
    docker_mgr = DockerManager(lock_dir=tmp_path / "locks", runner=runner)
    grader = CleanRoomGrader(docker_mgr)

    verdict = grader.grade(
        spec,
        base_workspace_dir=ws,
        patch_diff="",
        grader_bundle_path=bundle,
        run_salt="salt-sql",
    )

    assert verdict.visible_p3_passed is True
    assert verdict.hidden_functional_passed is True
    assert verdict.chaos_passed is False
    assert verdict.sla_violated is True
    assert verdict.chaos_rounds[2].safety_invariant_passed is False
    assert verdict.chaos_rounds[2].violation_reason == "SQL invariant check failed"
