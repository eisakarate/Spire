"""Batch 1 discovery (PLAN.md §10.1): files and directories → SQL files + C# / Python sources.

- Routing is by extension: ``.sql`` → T-SQL, ``.cs`` → csharp, ``.py`` → python; other files are skipped.
- Directories are walked recursively. Files whose path relative to the given directory matches one of the
  exclude globs (``**/bin/**``, ``**/Migrations/**`` …) are skipped, as are files over ``max_file_bytes``.
- A Python module id is the dotted path from the nearest directory that is not a package (no
  ``__init__.py``), so ``app/python/order_service.py`` is ``order_service`` and ``pkg/db/repo.py`` inside a
  package ``pkg`` is ``pkg.db.repo``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Iterable

from spire.config import DEFAULT_CODE_EXCLUDES

if TYPE_CHECKING:
    from spire.config import CodeSettings

LANGUAGE_BY_SUFFIX = {".sql": "sql", ".cs": "csharp", ".py": "python"}
DEFAULT_EXCLUDES = DEFAULT_CODE_EXCLUDES
DEFAULT_MAX_FILE_BYTES = 2 * 1024 * 1024


@dataclass
class CodeSource:
    rel: str                        # display path (posix), relative to the scan root
    language: str                   # csharp | python
    text: str
    module: str | None = None       # python module id
    path: Path | None = None

    @classmethod
    def from_text(cls, rel: str, text: str, *, language: str | None = None, module: str | None = None) -> CodeSource:
        lang = language or LANGUAGE_BY_SUFFIX.get(PurePosixPath(rel).suffix.lower())
        if lang not in ("csharp", "python"):
            raise ValueError(f"{rel}: not a C# or Python source")
        if lang == "python" and module is None:
            module = module_from_parts(PurePosixPath(rel).with_suffix("").parts[-1:])
        return cls(rel, lang, text, module)


@dataclass
class Discovery:
    sql: list[Path] = field(default_factory=list)
    code: list[CodeSource] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)     # (path, reason)
    warnings: list[str] = field(default_factory=list)


@lru_cache(maxsize=256)
def _glob_regex(pattern: str) -> re.Pattern[str]:
    out, i = [], 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("/**", i) and i + 3 == len(pattern):
            out.append("(?:/.*)?")
            i += 3
        elif pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif pattern[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    return re.compile("".join(out))


def glob_match(rel: str, pattern: str) -> bool:
    """``**`` spans directories, ``*`` / ``?`` stay within one; matched against the whole relative path."""
    return _glob_regex(pattern.replace("\\", "/")).fullmatch(rel.replace("\\", "/")) is not None


def module_from_parts(parts: Iterable[str]) -> str:
    parts = [p for p in parts if p]
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts) or "__main__"


def python_module(path: Path) -> str:
    parts = [path.stem]
    d = path.parent
    while (d / "__init__.py").is_file() and d.parent != d:
        parts.insert(0, d.name)
        d = d.parent
    return module_from_parts(parts)


def read_text(path: Path) -> str:
    data = path.read_bytes()
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("latin-1")


def discover(items: Iterable[str | Path], settings: CodeSettings | None = None) -> Discovery:
    excludes = tuple(settings.excludes) if settings else DEFAULT_EXCLUDES
    languages = set(settings.languages) if settings else {"csharp", "python"}
    max_bytes = settings.max_file_bytes if settings else DEFAULT_MAX_FILE_BYTES
    out = Discovery()

    def add(path: Path, rel: str) -> None:
        lang = LANGUAGE_BY_SUFFIX.get(path.suffix.lower())
        if lang is None:
            out.skipped.append((rel, "unsupported extension"))
            return
        if any(glob_match(rel, g) for g in excludes):
            out.skipped.append((rel, "excluded"))
            return
        if lang == "sql":
            out.sql.append(path)
            return
        if lang not in languages:
            out.skipped.append((rel, f"language {lang} disabled"))
            return
        size = path.stat().st_size
        if size > max_bytes:
            out.skipped.append((rel, "too large"))
            out.warnings.append(f"{rel}: skipped, {size} bytes > code.max_file_bytes ({max_bytes})")
            return
        out.code.append(CodeSource(rel, lang, read_text(path), python_module(path) if lang == "python" else None,
                                   path))

    for item in items:
        p = Path(item)
        if p.is_dir():
            for f in sorted(x for x in p.rglob("*") if x.is_file()):
                add(f, f.relative_to(p).as_posix())
        elif p.is_file():
            add(p, p.name)
        else:
            raise FileNotFoundError(str(item))
    return out


__all__ = ["DEFAULT_EXCLUDES", "DEFAULT_MAX_FILE_BYTES", "LANGUAGE_BY_SUFFIX", "CodeSource", "Discovery",
           "discover", "glob_match", "module_from_parts", "python_module", "read_text"]
