from __future__ import annotations

import ast
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PY_STACK_DIR = _REPO_ROOT / "stacks" / "python_fastapi_pg16"


def test_python_fastapi_pg16_assets_exist_and_have_lf_line_endings() -> None:
    expected_files = (
        _PY_STACK_DIR / "Dockerfile",
        _PY_STACK_DIR / "entrypoint.sh",
        _PY_STACK_DIR / "requirements.lock",
        _PY_STACK_DIR / "alembic_env_template.py",
        _REPO_ROOT / "stacks" / "node_express_prisma_pg16" / "README.md",
    )
    for path in expected_files:
        assert path.is_file(), f"Missing stack asset: {path}"
        raw = path.read_bytes()
        assert b"\r\n" not in raw, f"CRLF detected in {path}"


def test_entrypoint_configures_faketime_mt_and_pid1_uvicorn() -> None:
    entrypoint = (_PY_STACK_DIR / "entrypoint.sh").read_text(encoding="utf-8")
    assert "libfaketimeMT.so.1" in entrypoint
    assert "FAKETIME_DONT_FAKE_MONOTONIC=1" in entrypoint
    assert "exec uvicorn" in entrypoint
    assert 'exec bash -lc "${SBG_WORKER_CMD}"' in entrypoint


def test_dockerfile_and_requirements_lock_enforce_non_root_and_no_passlib() -> None:
    dockerfile = (_PY_STACK_DIR / "Dockerfile").read_text(encoding="utf-8")
    assert "FROM python:3.12-slim-bookworm" in dockerfile
    assert "libfaketime" in dockerfile
    assert "tzdata" in dockerfile
    assert "USER 1000:1000" in dockerfile

    reqs = (_PY_STACK_DIR / "requirements.lock").read_text(encoding="utf-8")
    assert "fastapi==" in reqs
    assert "sqlalchemy[asyncio]==" in reqs
    assert "asyncpg==" in reqs
    assert "bcrypt==" in reqs
    assert "passlib" not in reqs.lower()


def test_alembic_env_template_is_valid_python_using_nullpool() -> None:
    source = (_PY_STACK_DIR / "alembic_env_template.py").read_text(encoding="utf-8")
    ast.parse(source)
    assert "pool.NullPool" in source
    assert "async_engine_from_config" in source
