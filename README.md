# RepoStory

**A self-reflective repository-to-LinkedIn agent.**

RepoStory reads a code repository, retrieves the evidence that matters, drafts a LinkedIn post about the project, scores that draft against a rubric, and rewrites it until every claim is grounded.

> Most portfolio projects describe what they built. This one can explain itself.

---

## Why this exists

Engineers often have strong projects but weak project narratives. A README lists files; a LinkedIn post has to explain why the work matters, what was hard, and what was learned. The gap is usually not writing ability — it is evidence selection.

RepoStory treats the post as an evidence-backed artefact:

- every number, tool and context claim is linked to a retrieved chunk;
- a deterministic critic checks the draft against the evidence ledger;
- a revision engine turns each rubric issue into a targeted edit;
- the score before and after reflection is recorded in the run report.

Fluent prose is cheap. Traceable prose is the hard part.

## What the agent does

1. **Index** — scans the repository, skipping `.git`, virtual environments, the generated index, binaries and credential files.
2. **Chunk** — splits Markdown by heading and Python by AST node, then stores the path, line range, heading and kind with every chunk.
3. **Retrieve** — runs BM25 by default and optionally fuses BGE-small embeddings with weighted reciprocal rank fusion.
4. **Act** — exposes a tool registry for repository statistics, file inspection, code search, context lookup, git history, drafting, scoring, revision and saving.
5. **Reflect** — scores the draft on a 100-point rubric, converts issues into edits, re-scores, and keeps the best version.
6. **Report** — writes the post, a full tool trace, the evidence ledger, a social card and an evaluation report.

The loop is **plan → act → observe → reflect**. Every tool call is recorded with its arguments, observation, evidence IDs and latency.

## Generated artefacts

| Artefact | Path | What it shows |
|---|---|---|
| LinkedIn post | [`reports/linkedin_post.md`](reports/linkedin_post.md) | The final, human-reviewable post |
| Run report | [`reports/run_latest.md`](reports/run_latest.md) | Tool trace, evidence ledger, score delta |
| Machine-readable run | [`reports/run_latest.json`](reports/run_latest.json) | Same data as JSON |
| Social card | [`reports/social_card.svg`](reports/social_card.svg) | A 1200×630 card generated from the run |
| Evaluation | [`reports/evaluation.md`](reports/evaluation.md) | Retrieval metrics and reflection gain |
| Ollama-assisted run | [`reports/run_ollama.md`](reports/run_ollama.md) | The same trace with `qwen2.5:7b` polishing the prose |

The agent never publishes. A human reviews the post before it leaves the repository.

## Architecture

The full Mermaid source is in [`architecture.mmd`](architecture.mmd).

```mermaid
flowchart LR
    REPO["Repository"] --> SCAN["Scan + redact"]
    SCAN --> CHUNK["Structure-aware chunking"]
    CHUNK --> BM25["BM25"]
    CHUNK --> DENSE["BGE-small dense index<br/>(optional)"]
    BM25 --> RRF["Reciprocal rank fusion"]
    DENSE --> RRF
    RRF --> LEDGER[("Evidence ledger<br/>E1..En")]
    LEDGER --> DRAFT["Grounded draft"]
    DRAFT --> CRITIC["Critic<br/>100-point rubric"]
    CRITIC -->|issues| REVISE["Targeted revision"]
    REVISE --> CRITIC
    CRITIC -->|pass| POST["LinkedIn post + run report"]
    LLM["Optional LLM<br/>Ollama / OpenAI"] -.->|voice only| DRAFT
    POST --> HUMAN["Human review"]
```

Three properties matter more than the diagram:

- **The critic is deterministic.** The same draft and the same evidence always produce the same score. The LLM cannot grade its own homework.
- **The LLM is optional.** `--provider none` runs the full pipeline with zero model downloads and zero API keys.
- **The trace is the product.** A reader can follow any claim in the post back to a file and line range.

## Quick start

Requirements: Python 3.10+. The core runtime uses **only the standard library**.

```powershell
# Deterministic, no model, no API key
python agent.py --repo . --provider none --retrieval bm25

# With a local Ollama model (default when reachable)
ollama serve
ollama pull qwen2.5:7b
python agent.py --repo . --retrieval hybrid --allow-download
```

Outputs (written under the analysed repository):

```text
reports/linkedin_post.md
reports/run_latest.md
reports/run_latest.json
reports/social_card.svg
```

Run the evaluation harness:

```powershell
python evaluate.py --repo . --retrieval hybrid
```

### Analyse another repository

`--repo` is the repository under analysis, not the directory where RepoStory lives. Point it at any local checkout and the index, evidence ledger, post and reports all come from that checkout:

```powershell
python agent.py --repo ..\ai-academy-module-4 --provider none --retrieval bm25
python evaluate.py --repo ..\ai-academy-module-4 --provider none --retrieval bm25
```

The project name is inferred from the target's README, `pyproject.toml` or `package.json`; set `PROJECT_NAME` to override it. In this mode the post is written generically (project, structure, entry points, tests, dependencies) without the AI Academy / Ciklum framing. The labelled retrieval queries are specific to RepoStory's own files, so `evaluate.py` skips retrieval metrics for other repositories and still measures post quality and the reflection delta.

Outputs are written under the target repository's `reports/` directory. Use `--out` and `--report` to redirect them.

Run the tests (standard library `unittest`, no `pytest` required):

```powershell
python -m unittest discover -s tests -v
```

## Agent modes

| Mode | What happens | When to use |
|---|---|---|
| `scripted` | Fixed evidence plan, template draft, deterministic rubric and revision | Demos, CI, reproducibility |
| `assisted` | Same plan, plus one optional LLM polish and optional LLM revision | Normal use with Ollama or OpenAI |
| `react` | The LLM chooses the tool sequence through JSON actions | Experiments with a capable model |
| `auto` | `assisted` when an LLM is reachable, otherwise `scripted` | Default |

The deterministic critic remains the source of truth in every mode. In `react` mode the model can call tools freely, but its output is still scored against the evidence ledger and revised deterministically.

### Providers

| Provider | Flag | Notes |
|---|---|---|
| Auto | `--provider auto` | Ollama if reachable, then OpenAI, then template |
| Ollama | `--provider ollama` | Default model `qwen2.5:7b`, configurable with `OLLAMA_MODEL` |
| OpenAI | `--provider openai` | Needs `OPENAI_API_KEY`; optional `OPENAI_BASE_URL` |
| Template | `--provider template` | Forces deterministic mode |
| None | `--provider none` | Alias for deterministic mode |

CPU inference is slow with a 7B model (roughly 3 tokens/second on a laptop). The defaults use **one** polish call and a 600-second timeout, and the scripted path never waits for a model.

## How grounding works

Every retrieved chunk becomes an evidence item with a stable ID (`E1`, `E2`, …) and a source line range. The critic extracts verifiable claims from the draft:

- numbers and units (`78 pages`, `88 chunks`, `100-point`);
- technologies and proper nouns (`BGE`, `ChromaDB`, `Ciklum`);
- file paths (`repopost/critic.py`);
- required context (AI Academy, Ciklum, capstone, Module 4 predecessor).

Each claim is checked against the evidence text. Unsupported claims lower the grounding score and produce an issue code such as `unsupported_number` or `missing_ciklum`. The revision engine maps issue codes to specific edits, so reflection is not a vague "make it better" prompt.

### Rubric

| Dimension | Points | What it measures |
|---|---|---|
| Grounding | 25 | Claims are supported by the evidence ledger |
| Relevance | 20 | AI Academy @ Ciklum and the capstone context are present |
| Completeness | 20 | What it does, how it was built, why it matters |
| Clarity | 15 | Short sentences, readable structure, no filler |
| Format | 10 | Length, hashtags, call to action |
| Professionalism | 10 | No hype, no unsupported superlatives, human review noted |

The default pass score is 82/100. The first draft is intentionally incomplete: it omits the programme context, hashtags and the closing prompt, so the reflection loop has real work to do.

## Evaluation

`evaluate.py` measures two different things, because a fluent answer must not be allowed to hide bad retrieval:

- **Retrieval quality** — 14 hand-labelled queries, scored with Hit@1, Hit@3, Hit@5 and MRR.
- **Post quality** — three narrative angles (`technical`, `learning`, `launch`) scored with reflection off and on, so the delta is attributable to the loop.

The latest numbers are written to [`reports/evaluation.md`](reports/evaluation.md). The evaluation runs in `scripted` mode to isolate reflection; an optional `--with-llm` run reports the assisted result separately because generation is non-deterministic and CPU-bound.

### Latest measured results

Measured on the committed repository with `--retrieval bm25 --provider none`:

| Check | Result |
|---|---|
| Retrieval Hit@1 (14 labelled queries) | 64% |
| Retrieval Hit@3 | 100% |
| Retrieval MRR | 0.798 |
| Average score, reflection off | 73.3/100 |
| Average score, reflection on | 100/100 |
| Reflection gain | +26.7 points |
| LLM-assisted run (Ollama `qwen2.5:7b`) | 96/100 in ~280s |
| Test suite | 41 tests, all passing |

Hit@1 is deliberately reported next to Hit@3: the retriever often finds the right file but not always in first place. That is the kind of gap the evaluation exists to expose.

The Ollama-assisted run is kept in [`reports/run_ollama.md`](reports/run_ollama.md) and [`reports/linkedin_post_ollama.md`](reports/linkedin_post_ollama.md). On this machine the deterministic path scored higher, so it is the shipped post; the agent always keeps the best-scoring draft rather than the most expensive one.

## Project structure

```text
capstone/
├── agent.py                  # CLI: analyse a repo and generate the post
├── evaluate.py               # CLI: retrieval metrics + reflection delta
├── architecture.mmd          # Mermaid architecture
├── repopost/
│   ├── agent.py              # Orchestrator: scripted, assisted, react
│   ├── config.py             # Environment-driven settings
│   ├── corpus.py             # Scanner, chunker, index persistence
│   ├── retrieval.py          # BM25, dense index, weighted RRF
│   ├── tools.py              # Tool registry + evidence ledger
│   ├── critic.py             # 100-point rubric and claim extraction
│   ├── composer.py           # Grounded draft + targeted revision
│   ├── llm.py                # Ollama / OpenAI backends
│   ├── evaluation.py         # Retrieval and post evaluation
│   ├── report.py             # Markdown / JSON reports
│   ├── social_card.py        # Deterministic SVG card
│   ├── models.py             # Shared dataclasses
│   └── text.py               # Tokenisation, stemming, redaction
├── corpus/context/           # Grounded facts about the programme and predecessor
├── tests/                    # unittest suite
├── reports/                  # Generated outputs (committed as evidence)
└── data/index/               # Local index cache (git-ignored)
```

## Configuration

Copy [`.env.example`](.env.example) to `.env` and edit as needed. The most useful knobs:

| Variable | Default | Purpose |
|---|---|---|
| `RETRIEVAL_MODE` | `auto` | `auto`, `bm25`, `dense` or `hybrid` |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Dense retrieval model |
| `ALLOW_MODEL_DOWNLOAD` | `false` | Permit downloading the embedding model |
| `LLM_PROVIDER` | `auto` | `auto`, `openai`, `ollama`, `template`, `none` |
| `OLLAMA_MODEL` | `qwen2.5:7b` | Local model |
| `LLM_TIMEOUT_S` | `600` | CPU inference is slow; be generous |
| `REFLECTION_ROUNDS` | `2` | Maximum deterministic revision rounds |
| `PASS_SCORE` | `82` | Rubric threshold |

Secrets are read from the environment, never from the repository. The scanner redacts credential-like values before indexing, and `.env` is git-ignored.

## Built on Module 4

RepoStory is the capstone that follows the [Module 4 RAG chatbot](https://github.com/imfaber/rag-chatbot). That project turned 78 lecture pages (25 of them OCR) into 88 chunks, embedded them with BGE, stored them in ChromaDB and answered questions with hybrid dense + BM25 retrieval and citations.

The predecessor proves the RAG foundation. The capstone adds the agentic layer: tool calling, a plan → act → observe → reflect loop, a deterministic critic, a measurable revision loop and a communication artefact. The context files in [`corpus/context/`](corpus/context/) keep those facts retrievable, so the agent can describe its own lineage without inventing it.

## Limitations

- **The rubric is a heuristic, not an editor.** It rewards traceable claims, brevity and format compliance; it cannot judge whether a post is genuinely interesting.
- **The retrieval labels are small.** Hit@5 over 14 queries is a smoke test, not a benchmark.
- **CPU generation is slow.** A 7B model on a laptop is usable for one polish call, not for a long autonomous loop. That is why the deterministic path is the default demo.
- **PDF and code extraction are heuristic.** Unusual layouts or generated code can produce awkward chunks.
- **The agent does not publish.** Human review is a deliberate guardrail, not a missing feature.
- **Dense retrieval is optional.** Without `sentence-transformers` or a cached model, the agent falls back to BM25 and says so in the run notes.
