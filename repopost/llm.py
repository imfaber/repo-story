"""Optional LLM backends: Ollama (local), OpenAI-compatible, or none.

The agent is useful without an LLM.  When one is available it is used for voice
and revision, never as the source of truth: the deterministic critic still
checks every factual claim against the evidence ledger.
"""

from __future__ import annotations

import json
import logging
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from .config import Settings

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    pass


@dataclass
class LLMResponse:
    text: str
    provider: str
    model: str
    latency_s: float
    raw: dict[str, Any] = field(default_factory=dict)


class BaseLLM:
    name = "base"
    model = "unknown"

    def available(self) -> bool:
        return True

    def complete(
        self,
        system: str,
        user: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        raise NotImplementedError


class OpenAILLM(BaseLLM):
    name = "openai"

    def __init__(self, settings: Settings):
        if not settings.openai_api_key:
            raise LLMError("OPENAI_API_KEY is not set")
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise LLMError("The 'openai' package is not installed") from exc
        self.model = settings.llm_model
        self.temperature = settings.llm_temperature
        self.max_tokens = settings.llm_max_tokens
        self._client = OpenAI(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
        )

    def complete(
        self,
        system: str,
        user: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        started = time.time()
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=self.temperature if temperature is None else temperature,
                max_tokens=self.max_tokens if max_tokens is None else max_tokens,
            )
        except Exception as exc:
            raise LLMError(f"OpenAI request failed: {exc}") from exc
        text = (response.choices[0].message.content or "").strip()
        return LLMResponse(text, self.name, self.model, time.time() - started)


class OllamaLLM(BaseLLM):
    name = "ollama"

    def __init__(self, settings: Settings, model: str | None = None):
        self.model = model or settings.ollama_model
        self.url = settings.ollama_url.rstrip("/")
        self.temperature = settings.llm_temperature
        self.max_tokens = settings.llm_max_tokens
        self.timeout = settings.llm_timeout_s

    def available(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.url}/api/tags", timeout=3) as response:
                return response.status == 200
        except Exception:
            return False

    def list_models(self) -> list[str]:
        try:
            with urllib.request.urlopen(f"{self.url}/api/tags", timeout=5) as response:
                payload = json.loads(response.read().decode("utf-8"))
            return [item.get("name", "") for item in payload.get("models", [])]
        except Exception:
            return []

    def complete(
        self,
        system: str,
        user: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        payload = {
            "model": self.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "options": {
                "temperature": self.temperature if temperature is None else temperature,
                "num_predict": self.max_tokens if max_tokens is None else max_tokens,
                "num_ctx": 8192,
            },
        }
        request = urllib.request.Request(
            f"{self.url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        started = time.time()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            if exc.code == 404:
                raise LLMError(
                    f"Ollama model '{self.model}' is not installed. Run: ollama pull {self.model}"
                ) from exc
            raise LLMError(f"Ollama HTTP {exc.code}: {body[:300]}") from exc
        except Exception as exc:
            raise LLMError(f"Could not reach Ollama at {self.url}: {exc}") from exc
        text = (data.get("message", {}).get("content") or "").strip()
        return LLMResponse(text, self.name, self.model, time.time() - started, raw={"eval_count": data.get("eval_count")})


class ScriptedLLM(BaseLLM):
    """Test double that returns pre-written responses in order."""

    name = "scripted"
    model = "scripted"

    def __init__(self, responses: list[str]):
        self.responses = list(responses)
        self.prompts: list[tuple[str, str]] = []

    def complete(
        self,
        system: str,
        user: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        self.prompts.append((system, user))
        text = self.responses.pop(0) if self.responses else ""
        return LLMResponse(text, self.name, self.model, 0.0)


def build_llm(settings: Settings, provider: str | None = None) -> tuple[BaseLLM | None, list[str]]:
    requested = (provider or settings.llm_provider or "auto").lower()
    notes: list[str] = []

    if requested in {"none", "template", "offline"}:
        return None, ["LLM disabled; using the deterministic composer."]

    if requested == "openai":
        try:
            return OpenAILLM(settings), notes
        except LLMError as exc:
            notes.append(str(exc))
            return None, notes

    if requested == "ollama":
        llm = OllamaLLM(settings)
        if llm.available():
            return llm, notes
        notes.append(f"Ollama is not reachable at {settings.ollama_url}.")
        return None, notes

    # auto: prefer a hosted key, then a local Ollama, then deterministic mode.
    if settings.openai_api_key:
        try:
            return OpenAILLM(settings), notes
        except LLMError as exc:
            notes.append(str(exc))
    ollama = OllamaLLM(settings)
    if ollama.available():
        models = ollama.list_models()
        if any(model == ollama.model or model.startswith(ollama.model) for model in models):
            return ollama, notes
        notes.append(
            f"Ollama is running but '{ollama.model}' is not pulled. Available: {', '.join(models) or 'none'}."
        )
    else:
        notes.append(f"Ollama is not reachable at {settings.ollama_url}.")
    notes.append("Using the deterministic composer.")
    return None, notes


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract the first balanced JSON object from an LLM response."""

    if not text:
        return None
    cleaned = re.sub(r"^```(?:json)?\s*", "", text.strip(), flags=re.I)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    try:
        value = json.loads(cleaned)
        return value if isinstance(value, dict) else None
    except ValueError:
        pass
    start = cleaned.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(cleaned)):
        char = cleaned[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                try:
                    value = json.loads(cleaned[start : index + 1])
                    return value if isinstance(value, dict) else None
                except ValueError:
                    return None
    return None


def polish_prompt(
    draft: str,
    evidence_text: str,
    overview_summary: str,
    angle: str,
    min_chars: int,
    max_chars: int,
    self_analysis: bool = True,
) -> tuple[str, str]:
    if self_analysis:
        context_rule = (
            "Keep the AI Academy @ Ciklum context, the word 'capstone', "
            "the Module 4 RAG chatbot reference and the call to action. "
        )
    else:
        context_rule = (
            "Keep the project name, what the project does, how it is built and the call to action. "
        )
    system = (
        "You are a careful LinkedIn editor for a senior engineer. "
        "Rewrite the draft so it sounds human, specific and professional. "
        "Preserve every fact. Do not add numbers, metrics, tool names, employers, dates, URLs or claims "
        "that are not in the evidence. Keep the same paragraphs, in the same order: do not delete a "
        "paragraph or a specific fact. "
        f"{context_rule}"
        f"Return only the post text, between {min_chars} and {max_chars} characters, with 3-5 hashtags. "
        "No markdown headings. No emoji spam. No hype."
    )
    user = (
        f"ANGLE: {angle}\n\n"
        f"EVIDENCE (the only allowed source of facts):\n{evidence_text}\n\n"
        f"REPOSITORY FACTS:\n{overview_summary}\n\n"
        f"DRAFT TO REWRITE:\n{draft}\n\n"
        "Return the improved post only."
    )
    return system, user


def revision_prompt(
    post: str,
    critique: dict[str, Any],
    evidence_text: str,
    angle: str,
    min_chars: int,
    max_chars: int,
) -> tuple[str, str]:
    system = (
        "You are a precise editor. Fix only the issues listed in the critique. "
        "Do not invent facts, metrics or tool names. Preserve the author's voice. "
        f"Return only the final post, between {min_chars} and {max_chars} characters, "
        "with 3-5 hashtags and a closing question. No markdown headings."
    )
    user = (
        f"ANGLE: {angle}\n\n"
        f"CRITIQUE:\n{json.dumps(critique, indent=2, ensure_ascii=False)}\n\n"
        f"EVIDENCE (the only allowed source of facts):\n{evidence_text}\n\n"
        f"POST TO FIX:\n{post}\n\n"
        "Return the corrected post only."
    )
    return system, user


def clean_llm_post(text: str) -> str:
    """Remove common chat-wrapper noise without touching the post's content."""

    text = (text or "").strip()
    text = re.sub(r"^```(?:markdown|md|text)?\s*", "", text, flags=re.I)
    text = re.sub(r"\s*```$", "", text).strip()
    text = re.sub(
        r"^(?:here(?:'s| is) (?:the|an?) (?:improved |final |revised )?(?:linkedin )?post:?)\s*",
        "",
        text,
        flags=re.I,
    )
    text = re.sub(r"^(?:sure|certainly|of course)[,!.]?\s*", "", text, flags=re.I)
    return text.strip()


def react_system_prompt(
    tool_schemas: str, brief: str, max_steps: int, self_analysis: bool = True
) -> str:
    if self_analysis:
        purpose = (
            "inspect the repository and produce a grounded LinkedIn post about the project "
            "for the AI Academy Engineering Track at Ciklum."
        )
        context_tool = "Call search_repo at least once and knowledge_lookup at least once. "
    else:
        purpose = "inspect the repository and produce a grounded LinkedIn post about the project."
        context_tool = "Call search_repo at least once. "
    return (
        "You are RepoStory, an autonomous repository analyst. Your job is to "
        f"{purpose}\n\n"
        "You act one step at a time. Return exactly one JSON object per turn:\n"
        '{"thought": "why this step", "action": "tool_name", "args": {...}}\n'
        "or, when the post is ready:\n"
        '{"thought": "why it is ready", "action": "finish", "args": {"post": "..."}}\n\n'
        f"You have at most {max_steps} steps. Use tools to gather evidence before drafting. "
        f"{context_tool}"
        "Draft, then call score_post. If the score is below 82, call revise_post. "
        "Never invent facts: every number, tool and claim must come from a tool observation.\n\n"
        f"BRIEF:\n{brief}\n\n"
        f"TOOLS:\n{tool_schemas}"
    )
