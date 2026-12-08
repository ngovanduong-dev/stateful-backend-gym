"""Root-anchored POSIX glob compilation and workspace relative path validation."""

from __future__ import annotations

import re
from collections.abc import Iterable
from functools import lru_cache


def normalize_rel_posix_path(raw_path: str) -> str:
    """Validate and normalize a workspace-relative POSIX path without parent traversal."""
    if not raw_path or "\\" in raw_path or "\x00" in raw_path:
        raise ValueError(f"Invalid non-POSIX workspace path: {raw_path!r}")
    if raw_path.startswith("/"):
        raise ValueError(f"Absolute paths are not permitted: {raw_path!r}")

    segments = [seg for seg in raw_path.split("/") if seg and seg != "."]
    if not segments or any(seg == ".." for seg in segments):
        raise ValueError(f"Path traversal or empty relative path is forbidden: {raw_path!r}")
    return "/".join(segments)


def validate_glob_pattern(pattern: str) -> str:
    """Ensure a workspace glob pattern is root-relative, POSIX-formatted, and traversal-free."""
    if not pattern or not pattern.strip():
        raise ValueError("Glob pattern must not be empty.")
    if "\\" in pattern or "\x00" in pattern:
        raise ValueError(f"Glob pattern must use POSIX forward slashes: {pattern!r}")
    if pattern.startswith("/"):
        raise ValueError(f"Glob pattern must be workspace-relative, got leading '/': {pattern!r}")

    segments = pattern.split("/")
    if any(seg in ("", ".", "..") for seg in segments):
        raise ValueError(f"Invalid or traversal segment in glob pattern: {pattern!r}")
    return pattern


@lru_cache(maxsize=256)
def compile_posix_glob(pattern: str) -> re.Pattern[str]:
    """Compile a root-anchored POSIX glob supporting `*`, `?`, and `**` segments."""
    validate_glob_pattern(pattern)
    parts: list[str] = ["^"]
    i = 0
    n = len(pattern)

    while i < n:
        ch = pattern[i]
        if ch == "*":
            if i + 1 < n and pattern[i + 1] == "*":
                if i + 2 < n and pattern[i + 2] == "/":
                    parts.append("(?:.+/)?")
                    i += 3
                    continue
                parts.append(".*")
                i += 2
                continue
            parts.append("[^/]*")
            i += 1
        elif ch == "?":
            parts.append("[^/]")
            i += 1
        else:
            parts.append(re.escape(ch))
            i += 1

    parts.append("$")
    return re.compile("".join(parts))


def matches_any_glob(rel_path: str, patterns: Iterable[str]) -> bool:
    """Return True if normalized `rel_path` matches at least one root-anchored POSIX glob."""
    normalized = normalize_rel_posix_path(rel_path)
    return any(compile_posix_glob(pat).match(normalized) is not None for pat in patterns)
