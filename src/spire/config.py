"""Typed application settings (PLAN.md §9.1).

Values are layered, highest precedence first:

    overrides (kwargs, tests)  >  process env  >  .env  >  config/ollama.yaml  >  code defaults

Environment variables come in two forms:

* flat aliases for the common knobs (``OLLAMA_NUM_CTX``, ``OLLAMA_AUDIT_MODEL`` ...) — see FLAT_ENV_ALIASES;
* the nested form for everything else: ``OLLAMA__QUEUE__CONCURRENCY=2`` -> ``ollama.queue.concurrency``.

A small custom loader is used instead of pydantic-settings' sources so that flat aliases can target nested
fields and so ``describe()`` can report which layer every effective value came from. Pydantic models do
all validation.
"""

from __future__ import annotations

import functools
import ipaddress
import json
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import yaml
from dotenv import dotenv_values
from pydantic import AnyHttpUrl, BaseModel, ConfigDict, Field, PrivateAttr, field_validator, model_validator

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_YAML = REPO_ROOT / "config" / "ollama.yaml"
DEFAULT_DOTENV = REPO_ROOT / ".env"
DEFAULT_CODE_EXCLUDES = ("**/bin/**", "**/obj/**", "**/.venv*/**", "**/node_modules/**", "**/__pycache__/**",
                         "**/Migrations/**", "**/migrations/**")

_KEEP_ALIVE_RE = re.compile(r"^(-1|0|\d+(\.\d+)?(ms|s|m|h))$")


def _validate_keep_alive(v: Any) -> str:
    s = str(v).strip()
    if not _KEEP_ALIVE_RE.match(s):
        raise ValueError(f"keep_alive {v!r} must be a duration like '10m', '30s', '1h', or 0 / -1")
    return s


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


# --------------------------------------------------------------------------------------- Ollama sections
class OllamaTimeouts(_Strict):
    connect_s: float = Field(5.0, ge=1, le=60)
    embed_read_s: float = Field(30.0, ge=5, le=300)
    generate_read_s: float = Field(180.0, ge=30, le=1800)
    generate_total_s: float = Field(900.0, ge=30, le=7200)

    @model_validator(mode="after")
    def _total_covers_read(self) -> OllamaTimeouts:
        if self.generate_total_s < self.generate_read_s:
            raise ValueError("timeouts.generate_total_s must be >= timeouts.generate_read_s")
        return self


class OllamaModels(_Strict):
    embed: str = "nomic-embed-text"
    embed_dim: int = Field(768, ge=64, le=8192)
    audit: str = "qwen3:8b"
    audit_fallbacks: list[str] = Field(default_factory=list)
    allowed_audit_models: list[str] = Field(default_factory=lambda: ["qwen3:8b", "qwen3:14b", "qwen3:30b-a3b"])

    @field_validator("audit_fallbacks", mode="before")
    @classmethod
    def _csv(cls, v: Any) -> Any:
        if isinstance(v, str):
            return [p.strip() for p in v.split(",") if p.strip()]
        return v


class ChatOptions(_Strict):
    think: bool = False
    keep_alive: str = "10m"
    num_ctx: int = Field(8192, ge=2048, le=32768)
    num_predict: int = Field(1024, ge=128, le=4096)
    num_thread: int | None = None
    temperature: float = Field(0.1, ge=0.0, le=1.0)
    top_p: float = Field(0.9, ge=0.0, le=1.0)
    seed: int = 42

    @field_validator("keep_alive", mode="before")
    @classmethod
    def _keep_alive(cls, v: Any) -> str:
        return _validate_keep_alive(v)

    @field_validator("num_thread", mode="before")
    @classmethod
    def _num_thread(cls, v: Any) -> int | None:
        if v is None or (isinstance(v, str) and v.strip() in ("", "0")) or v == 0:
            return None  # auto: omitted from the request payload
        n = int(v)
        if n < 0:
            raise ValueError("num_thread must be >= 0 (0/empty = auto)")
        logical = os.cpu_count() or n
        if n > logical:
            raise ValueError(f"num_thread={n} exceeds the {logical} logical CPUs on this machine")
        return n

    @model_validator(mode="after")
    def _predict_fits(self) -> ChatOptions:
        if self.num_predict >= self.num_ctx // 4:
            raise ValueError(f"num_predict ({self.num_predict}) must be < num_ctx/4 ({self.num_ctx // 4})")
        return self


class EmbedOptions(_Strict):
    num_ctx: int = Field(2048, ge=512, le=8192)
    chunk_tokens: int = Field(1500, ge=128)
    keep_alive: str = "10m"

    @field_validator("keep_alive", mode="before")
    @classmethod
    def _keep_alive(cls, v: Any) -> str:
        return _validate_keep_alive(v)

    @model_validator(mode="after")
    def _chunk_fits(self) -> EmbedOptions:
        if self.chunk_tokens >= self.num_ctx:
            raise ValueError("embed.chunk_tokens must be < embed.num_ctx")
        return self


class BudgetSettings(_Strict):
    candidate_tokens: int = Field(4500, ge=500)
    context_lines: int = Field(15, ge=0, le=100)
    chars_per_token: float = Field(3.0, ge=2.5, le=4.5)


class QueueSettings(_Strict):
    concurrency: int = Field(1, ge=1, le=4)
    max_retries: int = Field(3, ge=0, le=10)
    backoff_s: list[float] = Field(default_factory=lambda: [1.0, 2.0, 4.0])
    auto_resume: bool = True
    health_poll_s: float = Field(15.0, ge=1, le=600)


class GovernanceSettings(_Strict):
    allow_any_model: bool = False
    allow_thinking: bool = False
    pin_digest: str | None = None


# Estimated fixed prompt parts (system+schema, known facts, Batch 2 statement, table DDL) — PLAN.md §9.3.
FIXED_PROMPT_TOKENS = 2000


class OllamaSettings(_Strict):
    base_url: AnyHttpUrl = AnyHttpUrl("http://localhost:11434")
    timeouts: OllamaTimeouts = Field(default_factory=OllamaTimeouts)
    models: OllamaModels = Field(default_factory=OllamaModels)
    chat: ChatOptions = Field(default_factory=ChatOptions)
    embed: EmbedOptions = Field(default_factory=EmbedOptions)
    budget: BudgetSettings = Field(default_factory=BudgetSettings)
    queue: QueueSettings = Field(default_factory=QueueSettings)
    governance: GovernanceSettings = Field(default_factory=GovernanceSettings)
    auto_pull: bool = False

    @property
    def url(self) -> str:
        return str(self.base_url).rstrip("/")

    @model_validator(mode="after")
    def _governance(self) -> OllamaSettings:
        if self.chat.think and not self.governance.allow_thinking:
            raise ValueError("chat.think=true requires governance.allow_thinking=true (PLAN.md §9.8)")
        if not self.governance.allow_any_model:
            allowed = {normalize_model_name(m) for m in self.models.allowed_audit_models}
            for m in [self.models.audit, *self.models.audit_fallbacks]:
                if normalize_model_name(m) not in allowed:
                    raise ValueError(
                        f"audit model {m!r} is not in models.allowed_audit_models; "
                        "add it there or set governance.allow_any_model=true"
                    )
        needed = self.budget.candidate_tokens + FIXED_PROMPT_TOKENS + self.chat.num_predict
        if needed > self.chat.num_ctx:
            raise ValueError(
                f"budget.candidate_tokens ({self.budget.candidate_tokens}) + fixed prompt (~{FIXED_PROMPT_TOKENS}) "
                f"+ num_predict ({self.chat.num_predict}) = {needed} exceeds num_ctx ({self.chat.num_ctx})"
            )
        return self

    def advisories(self) -> list[str]:
        """Non-fatal configuration warnings (surfaced by preflight and setup_env)."""
        out: list[str] = []
        host = urlparse(self.url).hostname or ""
        if not _is_loopback(host):
            out.append(f"base_url host {host!r} is not loopback: T-SQL would leave this machine (PLAN.md §9.8)")
        phys = physical_cores() if self.chat.num_thread else None  # probe only when a thread count is set
        if self.chat.num_thread and phys and self.chat.num_thread > phys:
            out.append(
                f"num_thread={self.chat.num_thread} exceeds {phys} physical cores; SMT threads rarely help "
                "llama.cpp and can starve the OS/UI"
            )
        if self.queue.concurrency > 1:
            out.append("queue.concurrency > 1 requires the Ollama server's OLLAMA_NUM_PARALLEL >= concurrency")
        return out


class QdrantSettings(_Strict):
    url: AnyHttpUrl = AnyHttpUrl("http://localhost:6333")
    collection: str = "spire_objects"


class CodeSettings(_Strict):
    """Application-code scanning (PLAN.md §10.1)."""

    languages: list[Literal["csharp", "python"]] = Field(default_factory=lambda: ["csharp", "python"])
    exclude_globs: list[str] = Field(default_factory=lambda: list(DEFAULT_CODE_EXCLUDES))
    extra_exclude_globs: list[str] = Field(default_factory=list)      # SPIRE_CODE_EXCLUDE, appended
    max_file_bytes: int = Field(default=2 * 1024 * 1024, gt=0)

    @field_validator("languages", "exclude_globs", "extra_exclude_globs", mode="before")
    @classmethod
    def _csv(cls, v: Any) -> Any:
        if isinstance(v, str):
            return [x.strip() for x in v.split(",") if x.strip()]
        return v

    @property
    def excludes(self) -> list[str]:
        return [*self.exclude_globs, *self.extra_exclude_globs]


class VectorMapSettings(_Strict):
    """2D vector-proximity map of a blast radius (PLAN.md §11.2)."""

    coupling_threshold: float = Field(default=0.75, ge=0.0, le=1.0)   # SPIRE_VECTOR_COUPLING
    related: int = Field(default=3, ge=0, le=20)                       # nearest neighbours per member
    limit: int = Field(default=150, ge=3, le=1000)                     # points per map
    max_clusters: int = Field(default=6, ge=2, le=12)
    seed: int = 42


class AppSettings(_Strict):
    ollama: OllamaSettings = Field(default_factory=OllamaSettings)
    qdrant: QdrantSettings = Field(default_factory=QdrantSettings)
    code: CodeSettings = Field(default_factory=CodeSettings)
    vector_map: VectorMapSettings = Field(default_factory=VectorMapSettings)

    # populated by load_settings(); private attribute, excluded from validation/serialisation
    _provenance: dict[str, str] = PrivateAttr(default_factory=dict)

    def describe(self) -> list[tuple[str, Any, str]]:
        """(dotted.path, effective value, source) for every leaf setting."""
        rows = []
        for path, value in _flatten(self.model_dump(mode="json")).items():
            rows.append((path, value, self._provenance.get(path, "default")))
        return rows


# --------------------------------------------------------------------------------------- loading
FLAT_ENV_ALIASES: dict[str, str] = {
    "OLLAMA_BASE_URL": "ollama.base_url",
    "OLLAMA_CONNECT_TIMEOUT": "ollama.timeouts.connect_s",
    "OLLAMA_EMBED_TIMEOUT": "ollama.timeouts.embed_read_s",
    "OLLAMA_GENERATE_TIMEOUT": "ollama.timeouts.generate_read_s",
    "OLLAMA_GENERATE_TOTAL_TIMEOUT": "ollama.timeouts.generate_total_s",
    "OLLAMA_EMBED_MODEL": "ollama.models.embed",
    "OLLAMA_EMBED_DIM": "ollama.models.embed_dim",
    "OLLAMA_AUDIT_MODEL": "ollama.models.audit",
    "OLLAMA_AUDIT_FALLBACK_MODELS": "ollama.models.audit_fallbacks",
    "OLLAMA_THINK": "ollama.chat.think",
    "OLLAMA_KEEP_ALIVE": "ollama.chat.keep_alive",
    "OLLAMA_NUM_CTX": "ollama.chat.num_ctx",
    "OLLAMA_NUM_PREDICT": "ollama.chat.num_predict",
    "OLLAMA_NUM_THREAD": "ollama.chat.num_thread",
    "OLLAMA_TEMPERATURE": "ollama.chat.temperature",
    "OLLAMA_TOP_P": "ollama.chat.top_p",
    "OLLAMA_SEED": "ollama.chat.seed",
    "OLLAMA_CANDIDATE_TOKENS": "ollama.budget.candidate_tokens",
    "OLLAMA_AUDIT_CONCURRENCY": "ollama.queue.concurrency",
    "OLLAMA_AUTO_PULL": "ollama.auto_pull",
    "QDRANT_URL": "qdrant.url",
    "QDRANT_COLLECTION": "qdrant.collection",
    "SPIRE_CODE_EXCLUDE": "code.extra_exclude_globs",
    "SPIRE_CODE_LANGUAGES": "code.languages",
    "SPIRE_CODE_MAX_FILE_BYTES": "code.max_file_bytes",
    "SPIRE_VECTOR_COUPLING": "vector_map.coupling_threshold",
}
_NESTED_PREFIXES = ("OLLAMA__", "QDRANT__")


def _env_layer(env: Mapping[str, str | None]) -> dict[str, Any]:
    """Map flat aliases and OLLAMA__A__B nested keys to dotted paths (flat aliases win on conflict)."""
    flat: dict[str, Any] = {}
    nested: dict[str, Any] = {}
    for key, raw in env.items():
        if raw is None:
            continue
        ukey = key.upper()
        if ukey in FLAT_ENV_ALIASES:
            flat[FLAT_ENV_ALIASES[ukey]] = _coerce(raw)
        elif ukey.startswith(_NESTED_PREFIXES):
            root, _, rest = ukey.partition("__")
            nested[".".join([root.lower(), *rest.lower().split("__")])] = _coerce(raw)
    return {**nested, **flat}


def _coerce(raw: str) -> Any:
    s = raw.strip()
    if s[:1] in "[{":
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            return s
    return s  # pydantic (lax mode) converts "8192" / "false" / "0.1" to the field type


def _yaml_layer(path: Path | None) -> dict[str, Any]:
    if path is None or not Path(path).is_file():
        return {}
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    return _flatten(data)


def load_settings(
    *,
    env: Mapping[str, str | None] | None = None,
    dotenv_path: Path | str | None = DEFAULT_DOTENV,
    yaml_path: Path | str | None = DEFAULT_YAML,
    **overrides: Any,
) -> AppSettings:
    """Build AppSettings from all layers. ``overrides`` use dotted keys with '__', e.g. ollama__chat__num_ctx=4096."""
    layers: list[tuple[str, dict[str, Any]]] = [
        ("yaml", _yaml_layer(Path(yaml_path) if yaml_path else None)),
        (".env", _env_layer(dotenv_values(dotenv_path)) if dotenv_path and Path(dotenv_path).is_file() else {}),
        ("env", _env_layer(os.environ if env is None else env)),
        ("override", {k.replace("__", "."): v for k, v in overrides.items()}),
    ]
    merged: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    for source, layer in layers:  # lowest precedence first; later layers overwrite
        for path, value in layer.items():
            merged[path] = value
            provenance[path] = source
    settings = AppSettings.model_validate(_unflatten(merged))
    settings._provenance = provenance
    return settings


# --------------------------------------------------------------------------------------- helpers
def normalize_model_name(name: str) -> str:
    """Ollama treats an untagged name as ':latest'."""
    name = name.strip()
    return name if ":" in name.split("/")[-1] else f"{name}:latest"


@functools.cache
def physical_cores() -> int | None:
    """Best-effort physical core count (None if unknown). Cached: the Windows probe spawns PowerShell."""
    try:
        import psutil  # type: ignore[import-not-found]

        return psutil.cpu_count(logical=False)
    except Exception:  # noqa: BLE001 - optional dependency
        pass
    if os.name == "nt":
        try:
            import subprocess

            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-CimInstance Win32_Processor | Measure-Object NumberOfCores -Sum).Sum"],
                capture_output=True, text=True, timeout=10,
            )
            return int(out.stdout.strip())
        except Exception:  # noqa: BLE001
            return None
    return None


def _is_loopback(host: str) -> bool:
    if host in ("localhost", ""):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _flatten(d: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        path = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, Mapping):
            out.update(_flatten(v, path))
        else:
            out[path] = v
    return out


def _unflatten(flat: Mapping[str, Any]) -> dict[str, Any]:
    root: dict[str, Any] = {}
    for path, value in flat.items():
        node = root
        *parents, leaf = path.split(".")
        for p in parents:
            node = node.setdefault(p, {})
            if not isinstance(node, dict):
                raise ValueError(f"setting {path!r} conflicts with a scalar at {p!r}")
        node[leaf] = value
    return root
