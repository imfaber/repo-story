"""Environment-driven configuration for RepoStory.

The core runtime uses only the Python standard library.  Optional extras
(``sentence-transformers`` for dense retrieval, ``openai`` for a hosted LLM)
are imported lazily so that ``python agent.py`` always works in a clean
environment.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

VERSION = "1.0.0"


def _clean_project_name(value: str) -> str:
    """Turn a README title or package name into a short display name."""

    value = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", value)
    value = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", value)
    value = re.sub(r"[*_`]", "", value)
    value = re.sub(r"\s+", " ", value).strip(" -:.")
    if not value:
        return ""
    if len(value) > 60:
        for separator in (" - ", " — ", ": "):
            if separator in value:
                value = value.split(separator, 1)[0].strip()
                break
    return value[:60].strip()


def infer_project_name(root: Path) -> str:
    """Infer the project name from the repository, not from the tool's name."""

    override = os.getenv("PROJECT_NAME", "").strip()
    if override:
        return _clean_project_name(override) or override

    for filename in ("README.md", "README.rst", "README.txt"):
        path = root / filename
        if not path.exists():
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for line in text.splitlines():
            match = re.match(r"^#\s+(.+?)\s*$", line.strip())
            if match:
                name = _clean_project_name(match.group(1))
                if name:
                    return name

    pyproject = root / "pyproject.toml"
    if pyproject.exists():
        try:
            text = pyproject.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            text = ""
        match = re.search(r'(?m)^\s*name\s*=\s*"([^"]+)"', text)
        if match:
            name = _clean_project_name(match.group(1))
            if name:
                return name

    package = root / "package.json"
    if package.exists():
        try:
            import json

            payload = json.loads(package.read_text(encoding="utf-8", errors="ignore"))
            name = _clean_project_name(str(payload.get("name") or ""))
            if name:
                return name
        except (OSError, ValueError, TypeError):
            pass

    name = _clean_project_name(root.name.replace("-", " ").replace("_", " "))
    return name.title() if name.islower() else (name or "Project")


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader (no third-party dependency)."""

    if not path.exists():
        return
    try:
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _env(name: str, default: str) -> str:
    return os.getenv(name, default).strip()


def _bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


@dataclass
class Settings:
    """All knobs for indexing, retrieval, generation and reflection."""

    repo_root: Path
    index_dir: Path
    reports_dir: Path

    # ------------------------------------------------------------- indexing
    max_chunk_chars: int = 900
    min_chunk_chars: int = 80
    chunk_overlap_chars: int = 120
    max_file_bytes: int = 200_000
    max_chunks: int = 6_000

    # ------------------------------------------------------------ retrieval
    retrieval_mode: str = "auto"  # auto | bm25 | dense | hybrid
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_batch_size: int = 32
    allow_model_download: bool = False
    top_k: int = 6
    candidate_k: int = 24
    rrf_k: int = 60
    dense_weight: float = 0.65
    sparse_weight: float = 1.0
    path_boost: float = 0.12  # multiplicative bonus when query terms appear in path/heading

    # ---------------------------------------------------------- generation
    llm_provider: str = "auto"  # auto | openai | ollama | template | none
    llm_model: str = "gpt-4o-mini"
    openai_api_key: str | None = None
    openai_base_url: str | None = None
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b"
    llm_temperature: float = 0.2
    llm_max_tokens: int = 700
    # CPU inference with a 7B model runs at roughly 3 tokens/second.  A 700
    # token answer can take several minutes, so the default timeout is generous
    # on purpose; override it with LLM_TIMEOUT_S on faster hardware.
    llm_timeout_s: int = 600

    # ---------------------------------------------------------- reflection
    reflection_rounds: int = 2
    pass_score: int = 82
    target_min_chars: int = 900
    target_max_chars: int = 2200
    min_hashtags: int = 3
    max_hashtags: int = 5

    # ------------------------------------------------------------- reporting
    project_name: str = ""
    context_dir: Path = field(default_factory=Path)

    def __post_init__(self) -> None:
        if not self.project_name:
            self.project_name = infer_project_name(self.repo_root)

    @classmethod
    def load(cls, repo_root: str | Path = ".") -> "Settings":
        root = Path(repo_root).expanduser().resolve()
        _load_dotenv(root / ".env")
        index_dir = Path(_env("INDEX_DIR", "data/index"))
        reports_dir = Path(_env("REPORTS_DIR", "reports"))
        context_dir = Path(_env("CONTEXT_DIR", "corpus/context"))
        return cls(
            repo_root=root,
            index_dir=index_dir if index_dir.is_absolute() else root / index_dir,
            reports_dir=reports_dir if reports_dir.is_absolute() else root / reports_dir,
            context_dir=context_dir if context_dir.is_absolute() else root / context_dir,
            max_chunk_chars=_int("MAX_CHUNK_CHARS", 900),
            min_chunk_chars=_int("MIN_CHUNK_CHARS", 80),
            chunk_overlap_chars=_int("CHUNK_OVERLAP_CHARS", 120),
            max_file_bytes=_int("MAX_FILE_BYTES", 200_000),
            max_chunks=_int("MAX_CHUNKS", 6_000),
            retrieval_mode=_env("RETRIEVAL_MODE", "auto").lower(),
            embedding_model=_env("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
            embedding_batch_size=_int("EMBEDDING_BATCH_SIZE", 32),
            allow_model_download=_bool("ALLOW_MODEL_DOWNLOAD", False),
            top_k=_int("TOP_K", 6),
            candidate_k=_int("CANDIDATE_K", 24),
            rrf_k=_int("RRF_K", 60),
            dense_weight=_float("DENSE_WEIGHT", 0.65),
            sparse_weight=_float("SPARSE_WEIGHT", 1.0),
            path_boost=_float("PATH_BOOST", 0.12),
            llm_provider=_env("LLM_PROVIDER", "auto").lower(),
            llm_model=_env("LLM_MODEL", "gpt-4o-mini"),
            openai_api_key=os.getenv("OPENAI_API_KEY") or None,
            openai_base_url=os.getenv("OPENAI_BASE_URL") or None,
            ollama_url=_env("OLLAMA_URL", "http://localhost:11434"),
            ollama_model=_env("OLLAMA_MODEL", "qwen2.5:7b"),
            llm_temperature=_float("LLM_TEMPERATURE", 0.2),
            llm_max_tokens=_int("LLM_MAX_TOKENS", 700),
            llm_timeout_s=_int("LLM_TIMEOUT_S", 600),
            reflection_rounds=_int("REFLECTION_ROUNDS", 2),
            pass_score=_int("PASS_SCORE", 82),
            target_min_chars=_int("TARGET_MIN_CHARS", 900),
            target_max_chars=_int("TARGET_MAX_CHARS", 2200),
            min_hashtags=_int("MIN_HASHTAGS", 3),
            max_hashtags=_int("MAX_HASHTAGS", 5),
            project_name=infer_project_name(root),
        )

    def ensure_dirs(self) -> None:
        for path in (self.index_dir, self.reports_dir, self.context_dir):
            path.mkdir(parents=True, exist_ok=True)
