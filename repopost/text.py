"""Small text utilities shared by indexing, retrieval, critique and composition."""

from __future__ import annotations

import re
from pathlib import Path

# Words that carry little retrieval signal in this corpus.  Code identifiers are
# intentionally not removed just because they look like common words.
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
    "can", "could", "did", "do", "does", "doing", "done", "for", "from", "had",
    "has", "have", "having", "he", "her", "here", "hers", "him", "his", "how",
    "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me", "more",
    "most", "my", "no", "nor", "not", "of", "off", "on", "once", "only", "or",
    "other", "our", "ours", "out", "over", "own", "same", "she", "should", "so",
    "some", "such", "than", "that", "the", "their", "theirs", "them", "then",
    "there", "these", "they", "this", "those", "through", "to", "too", "under",
    "until", "up", "very", "was", "we", "were", "what", "when", "where", "which",
    "while", "who", "whom", "why", "will", "with", "would", "you", "your",
    "yours", "also", "about", "above", "after", "again", "against", "all", "am",
    "any", "because", "before", "below", "between", "both", "during", "each",
    "few", "further", "myself", "ourselves", "themselves", "yourself",
}

# Query expansion makes the deterministic (offline) retrieval less brittle for
# broad questions such as "how was it built?".
EXPANSIONS: dict[str, tuple[str, ...]] = {
    "built": ("architecture", "implementation", "pipeline", "design"),
    "build": ("architecture", "implementation", "pipeline", "design"),
    "does": ("purpose", "overview", "agent", "workflow"),
    "do": ("purpose", "overview", "agent", "workflow"),
    "work": ("workflow", "pipeline", "loop", "architecture"),
    "works": ("workflow", "pipeline", "loop", "architecture"),
    "tool": ("tool", "registry", "calling", "action"),
    "tools": ("tool", "registry", "calling", "action"),
    "test": ("test", "evaluation", "rubric", "metric"),
    "tests": ("test", "evaluation", "rubric", "metric"),
    "scored": ("rubric", "critic", "score", "evaluation"),
    "score": ("rubric", "critic", "score", "evaluation"),
    "revised": ("revision", "revise", "critic", "feedback"),
    "revision": ("revise", "critic", "feedback", "composer"),
    "embeddings": ("embedding", "dense", "bge", "vector"),
    "embedding": ("dense", "bge", "vector", "sentence-transformers"),
    "retrieve": ("retrieval", "search", "bm25", "embedding", "rag"),
    "retrieval": ("retrieval", "search", "bm25", "embedding", "rag"),
    "context": ("ciklum", "academy", "module", "capstone"),
    "story": ("narrative", "post", "linkedin", "message"),
    "post": ("linkedin", "draft", "narrative", "message"),
    "chunk": ("chunking", "chunks", "split", "index", "corpus"),
    "chunks": ("chunking", "chunk", "split", "index", "corpus"),
    "chunked": ("chunking", "chunks", "split", "index", "corpus"),
    "split": ("chunk", "chunking", "corpus", "index"),
    "safe": ("security", "secret", "redact", "guardrail"),
    "secrets": ("security", "secret", "redact", "guardrail"),
    "run": ("usage", "quickstart", "cli", "command"),
    "architecture": ("pipeline", "design", "mermaid", "diagram"),
    "limitations": ("limitation", "tradeoff", "human review", "cpu"),
}

# A small, explicit stem map.  It is intentionally not a full stemmer: the
# goal is to make "retrieve" match "retrieval" and "chunks" match "chunk"
# without collapsing unrelated identifiers.
STEMS = {
    "retrieval": "retriev", "retrieve": "retriev", "retrieving": "retriev",
    "retrieved": "retriev", "retriever": "retriev",
    "embedding": "embedding", "embeddings": "embedding",
    "chunk": "chunk", "chunks": "chunk", "chunking": "chunk", "chunked": "chunk",
    "score": "score", "scores": "score", "scored": "score", "scoring": "score",
    "revise": "revis", "revised": "revis", "revision": "revis", "revising": "revis",
    "tool": "tool", "tools": "tool",
    "file": "file", "files": "file",
    "test": "test", "tests": "test",
    "line": "line", "lines": "line",
    "commit": "commit", "commits": "commit",
    "page": "page", "pages": "page",
    "slide": "slide", "slides": "slide",
    "agent": "agent", "agents": "agent",
    "system": "system", "systems": "system",
    "model": "model", "models": "model",
    "source": "source", "sources": "source",
    "query": "query", "queries": "query",
    "result": "result", "results": "result",
    "post": "post", "posts": "post",
    "draft": "draft", "drafts": "draft",
    "issue": "issue", "issues": "issue",
    "claim": "claim", "claims": "claim",
    "rubric": "rubric", "rubrics": "rubric",
    "context": "context", "contexts": "context",
}

TOKEN_RE = re.compile(r"[A-Za-z0-9_+#.\-]+")
CAMEL_RE = re.compile(r"([a-z0-9])([A-Z])")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("openai_key", re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}\b")),
    ("github_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("github_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("aws_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    (
        "assigned_secret",
        re.compile(
            r"(?i)\b(api[_-]?key|token|secret|password|passwd)\b\s*[:=]\s*[\"']?"
            r"([A-Za-z0-9_\-]{8,})"
        ),
    ),
)


def tokenize(text: str, expand: bool = False) -> list[str]:
    """Tokenize prose and code identifiers.

    ``expand=True`` adds a small hand-written synonym set.  This is deliberately
    simple and inspectable: a reviewer can see exactly why a chunk was found.
    """

    text = text.replace("_", " ").replace("-", " ")
    text = CAMEL_RE.sub(r"\1 \2", text)
    tokens: list[str] = []
    for raw in TOKEN_RE.findall(text):
        token = raw.lower().strip(".")
        if len(token) < 2 or token in STOPWORDS or token.isdigit():
            continue
        tokens.append(token)
    if expand:
        extra: list[str] = []
        for token in tokens:
            extra.extend(EXPANSIONS.get(token, ()))
        tokens.extend(extra)
    return [STEMS.get(token, token) for token in tokens]


def unique_tokens(text: str, expand: bool = False) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for token in tokenize(text, expand=expand):
        if token not in seen:
            seen.add(token)
            result.append(token)
    return result


def split_sentences(text: str) -> list[str]:
    """Split prose into sentences while keeping bullet lines intact."""

    text = normalize_ws(text)
    if not text:
        return []
    sentences: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(("-", "*", "•")) or re.match(r"^\d+[.)]\s", line):
            sentences.append(line)
            continue
        sentences.extend(part.strip() for part in SENTENCE_RE.split(line) if part.strip())
    return sentences


def normalize_ws(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def word_count(text: str) -> int:
    return len(re.findall(r"\b[\w'’-]+\b", text))


def char_count(text: str) -> int:
    return len(text.strip())


def truncate(text: str, limit: int) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    if limit <= 3:
        return text[:limit]
    cut = text[: limit - 3]
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0].rstrip(" ,;:")
    return cut + "..."


def redact_secrets(text: str) -> str:
    """Remove credential-looking values before they enter an index or a report."""

    for _name, pattern in SECRET_PATTERNS:
        if _name == "assigned_secret":
            text = pattern.sub(lambda m: f"{m.group(1)}=[REDACTED]", text)
        else:
            text = pattern.sub("[REDACTED]", text)
    return text


def secret_findings(text: str) -> list[str]:
    found: list[str] = []
    for name, pattern in SECRET_PATTERNS:
        if pattern.search(text):
            found.append(name)
    return found


def is_probably_binary(data: bytes) -> bool:
    if not data:
        return False
    if b"\x00" in data[:4096]:
        return True
    sample = data[:4096]
    printable = sum(1 for byte in sample if byte in b"\n\r\t" or 32 <= byte < 127)
    return printable / max(1, len(sample)) < 0.85


def read_text_file(path: Path, max_bytes: int = 200_000) -> str | None:
    try:
        data = path.read_bytes()[: max_bytes + 1]
    except OSError:
        return None
    if len(data) > max_bytes or is_probably_binary(data):
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("utf-8", errors="replace")


def numbered_lines(text: str, start: int = 1) -> str:
    lines = text.splitlines()
    width = len(str(start + len(lines) - 1))
    return "\n".join(f"{str(i).rjust(width)} | {line}" for i, line in enumerate(lines, start=start))


def slugify(text: str, limit: int = 60) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:limit].strip("-") or "item"
