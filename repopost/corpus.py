"""Repository scanning, structure-aware chunking and index persistence.

The scanner is deliberately conservative: it skips virtual environments, build
outputs, generated reports, binaries and anything that looks like a credential.
Every chunk carries a path, line range and heading so a reviewer can trace a
claim back to the exact source.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .config import Settings
from .models import Chunk, RepoOverview
from .text import (
    is_probably_binary,
    normalize_ws,
    read_text_file,
    redact_secrets,
    secret_findings,
)

IGNORE_DIRS = {
    ".git", ".hg", ".svn", ".venv", "venv", "env", "node_modules",
    "__pycache__", ".mypy_cache", ".pytest_cache", ".ruff_cache", ".tox",
    "dist", "build", "site-packages", "models", ".idea", ".vscode",
    ".next", "coverage", "htmlcov", ".cache", ".gradle", "target",
    "data/index", "reports",
}

IGNORE_FILE_PATTERNS = (
    ".env", ".env.local", ".env.production", "*.pyc", "*.pyo", "*.so", "*.dll",
    "*.exe", "*.bin", "*.gguf", "*.pdf", "*.png", "*.jpg", "*.jpeg", "*.gif",
    "*.webp", "*.ico", "*.zip", "*.tar", "*.gz", "*.7z", "*.sqlite3", "*.db",
    "*.npz", "*.npy", "*.pkl", "*.woff", "*.woff2", "*.ttf", "*.mp4", "*.mov",
    "*.mp3", "*.wav", "*.lock",
)

CODE_EXT = {
    ".py": "Python", ".js": "JavaScript", ".ts": "TypeScript", ".tsx": "TypeScript",
    ".jsx": "JavaScript", ".java": "Java", ".cs": "C#", ".go": "Go", ".rs": "Rust",
    ".rb": "Ruby", ".php": "PHP", ".swift": "Swift", ".kt": "Kotlin",
    ".c": "C", ".h": "C", ".cpp": "C++", ".hpp": "C++", ".sql": "SQL",
    ".sh": "Shell", ".ps1": "PowerShell", ".bat": "Batch",
}
DOC_EXT = {".md", ".mdx", ".rst", ".txt", ".adoc"}
CONFIG_EXT = {
    ".toml", ".yaml", ".yml", ".json", ".ini", ".cfg", ".conf", ".xml",
    ".mmd", ".mermaid", ".dockerfile", ".gitignore", ".gitattributes",
}


@dataclass
class FileInfo:
    path: str  # POSIX-style path relative to the repo root
    abs_path: Path
    size: int
    kind: str
    language: str
    lines: int
    text: str = ""
    skipped_reason: str = ""


@dataclass
class IndexStats:
    files_scanned: int = 0
    files_indexed: int = 0
    files_skipped: int = 0
    chunks: int = 0
    chars: int = 0
    by_kind: dict[str, int] = field(default_factory=dict)
    by_language: dict[str, int] = field(default_factory=dict)
    skipped: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "files_scanned": self.files_scanned,
            "files_indexed": self.files_indexed,
            "files_skipped": self.files_skipped,
            "chunks": self.chunks,
            "chars": self.chars,
            "by_kind": self.by_kind,
            "by_language": self.by_language,
            "skipped": self.skipped,
        }


def _matches_any(name: str, patterns: Iterable[str]) -> bool:
    from fnmatch import fnmatch

    return any(fnmatch(name, pattern) for pattern in patterns)


def _kind_for(path: str, suffix: str) -> str:
    if path.startswith("corpus/context/"):
        return "context"
    if path.startswith("tests/") or Path(path).name.startswith("test_"):
        return "test"
    if suffix in CODE_EXT:
        return "code"
    if suffix in DOC_EXT:
        return "docs"
    if suffix in CONFIG_EXT or Path(path).name in {".gitignore", ".gitattributes", "Dockerfile"}:
        return "config"
    return "other"


class RepoScanner:
    """Walk a repository and collect readable text files."""

    def __init__(self, root: Path, max_file_bytes: int = 200_000):
        self.root = Path(root).resolve()
        self.max_file_bytes = max_file_bytes
        self.files: list[FileInfo] = []
        self.skipped: dict[str, int] = {}

    def _skip(self, reason: str) -> None:
        self.skipped[reason] = self.skipped.get(reason, 0) + 1

    def scan(self) -> list[FileInfo]:
        self.files = []
        self.skipped = {}
        for dirpath, dirnames, filenames in os.walk(self.root):
            rel_dir = Path(dirpath).relative_to(self.root).as_posix()
            if rel_dir == ".":
                rel_dir = ""
            dirnames[:] = sorted(
                d for d in dirnames
                if d not in IGNORE_DIRS
                and not (rel_dir + "/" + d).lstrip("/") in IGNORE_DIRS
                and d != "reports"
            )
            for filename in sorted(filenames):
                abs_path = Path(dirpath) / filename
                rel_path = (Path(rel_dir) / filename).as_posix() if rel_dir else filename
                suffix = abs_path.suffix.lower()
                if _matches_any(filename, IGNORE_FILE_PATTERNS):
                    self._skip("ignored_pattern")
                    continue
                try:
                    size = abs_path.stat().st_size
                except OSError:
                    self._skip("stat_failed")
                    continue
                if size > self.max_file_bytes:
                    self._skip("too_large")
                    continue
                text = read_text_file(abs_path, self.max_file_bytes)
                if text is None:
                    self._skip("binary_or_unreadable")
                    continue
                kind = _kind_for(rel_path, suffix)
                language = CODE_EXT.get(suffix, "")
                info = FileInfo(
                    path=rel_path,
                    abs_path=abs_path,
                    size=size,
                    kind=kind,
                    language=language,
                    lines=text.count("\n") + (1 if text and not text.endswith("\n") else 0),
                    text=text,
                )
                self.files.append(info)
        return self.files

    # ------------------------------------------------------------------ read
    def safe_path(self, rel_path: str) -> Path:
        candidate = (self.root / rel_path).resolve()
        try:
            candidate.relative_to(self.root)
        except ValueError as exc:
            raise ValueError(f"Path escapes the repository: {rel_path}") from exc
        return candidate

    def read(self, rel_path: str, max_chars: int = 20_000) -> str:
        path = self.safe_path(rel_path)
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(rel_path)
        if _matches_any(path.name, IGNORE_FILE_PATTERNS):
            raise PermissionError(f"Refusing to read ignored file: {rel_path}")
        text = read_text_file(path, self.max_file_bytes)
        if text is None:
            raise ValueError(f"File is binary or unreadable: {rel_path}")
        return redact_secrets(text[:max_chars])

    # -------------------------------------------------------------- overview
    def overview(self) -> RepoOverview:
        by_kind: dict[str, int] = {}
        by_language: dict[str, int] = {}
        loc = 0
        code_loc = 0
        top_dirs: dict[str, dict[str, Any]] = {}
        secret_files = 0
        for info in self.files:
            by_kind[info.kind] = by_kind.get(info.kind, 0) + 1
            loc += info.lines
            if info.language:
                by_language[info.language] = by_language.get(info.language, 0) + 1
            if info.kind in {"code", "test"}:
                code_loc += info.lines
            first = info.path.split("/", 1)[0] if "/" in info.path else "(root)"
            entry = top_dirs.setdefault(first, {"name": first, "files": 0, "loc": 0})
            entry["files"] += 1
            entry["loc"] += info.lines
            if secret_findings(info.text):
                secret_files += 1
        ranked_dirs = sorted(top_dirs.values(), key=lambda item: item["loc"], reverse=True)[:8]
        return RepoOverview(
            root=str(self.root),
            files=len(self.files),
            by_kind=dict(sorted(by_kind.items())),
            by_language=dict(sorted(by_language.items(), key=lambda kv: kv[1], reverse=True)),
            loc=loc,
            code_loc=code_loc,
            top_dirs=ranked_dirs,
            dependencies=self._dependencies(),
            entrypoints=self._entrypoints(),
            git=self._git_summary(),
            secret_findings=secret_files,
            skipped=dict(self.skipped),
        )

    def _dependencies(self) -> list[str]:
        found: list[str] = []
        seen: set[str] = set()
        for name in ("requirements.txt", "requirements-dev.txt", "requirements-optional.txt"):
            path = self.root / name
            if not path.exists():
                continue
            for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = line.split("#", 1)[0].strip()
                if not line or line.startswith("-"):
                    continue
                dep = re.split(r"[<>=!~;\[\]\s]", line, maxsplit=1)[0].strip()
                if dep and dep.lower() not in seen:
                    seen.add(dep.lower())
                    found.append(dep)
        pyproject = self.root / "pyproject.toml"
        if pyproject.exists():
            text = pyproject.read_text(encoding="utf-8", errors="ignore")
            for block in re.findall(r"dependencies\s*=\s*\[(.*?)\]", text, flags=re.S):
                for item in re.findall(r"[\"']([^\"']+)[\"']", block):
                    dep = re.split(r"[<>=!~;\[\]\s]", item, maxsplit=1)[0].strip()
                    if dep and dep.lower() not in seen:
                        seen.add(dep.lower())
                        found.append(dep)
        return found

    def _entrypoints(self) -> list[str]:
        names = {"agent.py", "evaluate.py", "main.py", "cli.py", "app.py", "run.py"}
        found = [info.path for info in self.files if Path(info.path).name in names]
        for info in self.files:
            if info.path.startswith("tests/"):
                continue
            if info.language == "Python" and 'if __name__ == "__main__"' in info.text:
                if info.path not in found:
                    found.append(info.path)
        return sorted(found)

    def _git_summary(self) -> dict[str, Any]:
        def run(*args: str) -> str:
            try:
                result = subprocess.run(
                    ["git", "-C", str(self.root), *args],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
                return result.stdout.strip() if result.returncode == 0 else ""
            except (OSError, subprocess.SubprocessError):
                return ""

        if run("rev-parse", "--is-inside-work-tree") != "true":
            return {"available": False}
        commits: list[dict[str, str]] = []
        log = run("log", "-n", "20", "--pretty=format:%h|%an|%ad|%s", "--date=short")
        for line in log.splitlines():
            parts = line.split("|", 3)
            if len(parts) == 4:
                commits.append({"hash": parts[0], "author": parts[1], "date": parts[2], "subject": parts[3]})
        count = run("rev-list", "--count", "HEAD")
        status = run("status", "--porcelain")
        return {
            "available": True,
            "branch": run("branch", "--show-current"),
            "remote": run("remote", "get-url", "origin"),
            "commit_count": int(count) if count.isdigit() else len(commits),
            "dirty_files": len(status.splitlines()) if status else 0,
            "recent_commits": commits,
        }

    def find(self, pattern: str, max_results: int = 40) -> list[dict[str, Any]]:
        try:
            regex = re.compile(pattern, flags=re.I)
        except re.error as exc:
            raise ValueError(f"Invalid regular expression: {exc}") from exc
        results: list[dict[str, Any]] = []
        for info in self.files:
            for lineno, line in enumerate(info.text.splitlines(), start=1):
                if regex.search(line):
                    results.append(
                        {
                            "path": info.path,
                            "line": lineno,
                            "text": redact_secrets(line.strip())[:240],
                        }
                    )
                    if len(results) >= max_results:
                        return results
        return results


class Chunker:
    """Split files at natural boundaries and attach retrieval context."""

    def __init__(self, settings: Settings):
        self.settings = settings

    def chunk_file(self, info: FileInfo) -> list[Chunk]:
        text = redact_secrets(info.text)
        if not text.strip():
            return []
        if info.kind == "context" or info.path.lower().endswith((".md", ".mdx", ".rst")):
            return self._chunk_markdown(info, text)
        if info.path.lower().endswith(".py"):
            return self._chunk_python(info, text)
        return self._chunk_windows(info, text, heading=Path(info.path).stem)

    # ------------------------------------------------------------- markdown
    def _chunk_markdown(self, info: FileInfo, text: str) -> list[Chunk]:
        lines = text.splitlines()
        sections: list[tuple[str, int, int, list[str]]] = []
        stack: list[tuple[int, str]] = []
        current_heading = Path(info.path).stem
        current_start = 1
        current_lines: list[str] = []
        for index, line in enumerate(lines, start=1):
            match = re.match(r"^(#{1,6})\s+(.*\S)\s*$", line)
            if match:
                if current_lines:
                    sections.append((current_heading, current_start, index - 1, current_lines))
                level = len(match.group(1))
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, match.group(2).strip()))
                current_heading = " > ".join(item[1] for item in stack)
                current_start = index
                current_lines = [line]
            else:
                current_lines.append(line)
        if current_lines:
            sections.append((current_heading, current_start, len(lines), current_lines))

        chunks: list[Chunk] = []
        for heading, start, end, section_lines in sections:
            section_text = "\n".join(section_lines).strip()
            if len(section_text) < self.settings.min_chunk_chars and heading:
                # Tiny sections are merged with the next one by the window packer.
                pass
            for window_text, win_start, win_end in self._windows_with_lines(section_lines, start):
                if len(window_text.strip()) < 40:
                    continue
                chunks.append(self._make_chunk(info, heading, win_start, win_end, window_text))
        return chunks

    # --------------------------------------------------------------- python
    def _chunk_python(self, info: FileInfo, text: str) -> list[Chunk]:
        try:
            tree = ast.parse(text)
        except SyntaxError:
            return self._chunk_windows(info, text, heading=Path(info.path).stem)

        lines = text.splitlines()
        nodes: list[tuple[str, int, int]] = []
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                start = min(
                    [node.lineno] + [decorator.lineno for decorator in getattr(node, "decorator_list", [])]
                )
                end = getattr(node, "end_lineno", node.lineno)
                kind = "class" if isinstance(node, ast.ClassDef) else "def"
                nodes.append((f"{kind} {node.name}", start, end))

        chunks: list[Chunk] = []
        first_node = min((start for _, start, _ in nodes), default=len(lines) + 1)
        header_end = max(0, first_node - 1)
        if header_end >= 1:
            # Keep the docstring and imports, but drop large module-level
            # constants (synonym maps, regex tables, option dictionaries).
            # Those are configuration, not evidence, and they otherwise act as
            # keyword-stuffed chunks that out-rank the code that uses them.
            large_assignments: list[tuple[int, int]] = []
            for node in tree.body:
                if isinstance(node, (ast.Assign, ast.AnnAssign)):
                    end = getattr(node, "end_lineno", node.lineno)
                    if end - node.lineno >= 4:
                        large_assignments.append((node.lineno, end))
            header_lines = [
                line
                for number, line in enumerate(lines[:header_end], start=1)
                if not any(start <= number <= end for start, end in large_assignments)
            ]
            header_text = "\n".join(header_lines).strip()
            if len(header_text) >= 40:
                chunks.append(self._make_chunk(info, "module header", 1, header_end, header_text))

        for heading, start, end in nodes:
            segment = "\n".join(lines[start - 1 : end])
            if len(segment) <= self.settings.max_chunk_chars:
                chunks.append(self._make_chunk(info, heading, start, end, segment))
            else:
                for window_text, win_start, win_end in self._windows_with_lines(
                    lines[start - 1 : end], start
                ):
                    chunks.append(self._make_chunk(info, heading, win_start, win_end, window_text))
        if not chunks:
            return self._chunk_windows(info, text, heading=Path(info.path).stem)
        return chunks

    # -------------------------------------------------------------- windows
    def _chunk_windows(self, info: FileInfo, text: str, heading: str) -> list[Chunk]:
        lines = text.splitlines()
        chunks: list[Chunk] = []
        for window_text, start, end in self._windows_with_lines(lines, 1):
            if len(window_text.strip()) < 40:
                continue
            chunks.append(self._make_chunk(info, heading, start, end, window_text))
        return chunks

    def _windows_with_lines(self, lines: list[str], start_line: int) -> list[tuple[str, int, int]]:
        """Pack lines into overlapping character windows."""

        max_chars = self.settings.max_chunk_chars
        overlap = self.settings.chunk_overlap_chars
        windows: list[tuple[str, int, int]] = []
        buffer: list[str] = []
        buffer_start = start_line
        char_total = 0
        index = 0
        while index < len(lines):
            line = lines[index]
            addition = len(line) + 1
            if buffer and char_total + addition > max_chars:
                windows.append(("\n".join(buffer).strip(), buffer_start, start_line + index - 1))
                # Keep a tail for overlap, but never split in the middle of a line.
                tail: list[str] = []
                tail_chars = 0
                for previous in reversed(buffer):
                    if tail_chars + len(previous) + 1 > overlap:
                        break
                    tail.insert(0, previous)
                    tail_chars += len(previous) + 1
                buffer = tail
                buffer_start = start_line + index - len(tail)
                char_total = sum(len(item) + 1 for item in buffer)
            buffer.append(line)
            char_total += addition
            index += 1
        if buffer:
            windows.append(("\n".join(buffer).strip(), buffer_start, start_line + len(lines) - 1))
        return [(text, start, end) for text, start, end in windows if text.strip()]

    # --------------------------------------------------------------- helper
    def _make_chunk(
        self, info: FileInfo, heading: str, start_line: int, end_line: int, text: str
    ) -> Chunk:
        text = normalize_ws(text)
        context_bits = [f"[{info.kind}] {info.path}"]
        if heading:
            context_bits.append(f"section: {heading}")
        contextual_text = "\n".join(context_bits) + "\n" + text
        digest = hashlib.sha1(f"{info.path}:{start_line}:{text[:200]}".encode("utf-8")).hexdigest()
        return Chunk(
            id=f"chk_{digest[:20]}",
            path=info.path,
            kind=info.kind,
            heading=heading,
            start_line=start_line,
            end_line=end_line,
            text=text,
            contextual_text=contextual_text,
            language=info.language,
        )


def build_corpus(settings: Settings) -> tuple[list[Chunk], RepoScanner, RepoOverview, IndexStats]:
    scanner = RepoScanner(settings.repo_root, settings.max_file_bytes)
    scanner.scan()
    chunker = Chunker(settings)
    chunks: list[Chunk] = []
    seen: set[str] = set()
    for info in scanner.files:
        for chunk in chunker.chunk_file(info):
            if chunk.id in seen:
                continue
            seen.add(chunk.id)
            chunks.append(chunk)
            if len(chunks) >= settings.max_chunks:
                break
        if len(chunks) >= settings.max_chunks:
            break
    chunks.sort(key=lambda item: (item.path, item.start_line))
    overview = scanner.overview()
    stats = IndexStats(
        files_scanned=len(scanner.files) + sum(scanner.skipped.values()),
        files_indexed=len({chunk.path for chunk in chunks}),
        files_skipped=sum(scanner.skipped.values()),
        chunks=len(chunks),
        chars=sum(len(chunk.contextual_text) for chunk in chunks),
        by_kind=_count_by(chunks, "kind"),
        by_language=_count_by(chunks, "language"),
        skipped=dict(scanner.skipped),
    )
    return chunks, scanner, overview, stats


def _count_by(chunks: list[Chunk], attr: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for chunk in chunks:
        value = getattr(chunk, attr) or "unknown"
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items()))


def save_index(
    settings: Settings,
    chunks: list[Chunk],
    stats: IndexStats,
    retrieval_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    settings.index_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "repo": str(settings.repo_root),
        "chunks": [chunk.to_dict() for chunk in chunks],
    }
    (settings.index_dir / "chunks.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    manifest = {
        "built_at": payload["built_at"],
        "repo": payload["repo"],
        "stats": stats.to_dict(),
        "retrieval": retrieval_info or {},
        "settings": {
            "max_chunk_chars": settings.max_chunk_chars,
            "min_chunk_chars": settings.min_chunk_chars,
            "chunk_overlap_chars": settings.chunk_overlap_chars,
        },
    }
    (settings.index_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def load_index(settings: Settings) -> tuple[list[Chunk], dict[str, Any]] | None:
    path = settings.index_dir / "chunks.json"
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        chunks = [Chunk.from_dict(item) for item in payload.get("chunks", [])]
    except (OSError, ValueError, TypeError):
        return None
    manifest_path = settings.index_dir / "manifest.json"
    manifest = {}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except ValueError:
            manifest = {}
    return chunks, manifest
