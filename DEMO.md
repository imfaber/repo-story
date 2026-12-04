# Demo guide

A three-minute screen recording is enough to show the whole system. The demo is designed to work **without a network connection, an API key, or a GPU**.

## Before recording

```powershell
cd path\to\capstone
python --version          # 3.10+
python -m unittest discover -s tests -v
```

Optional, for the LLM segment:

```powershell
ollama serve
ollama pull qwen2.5:7b
```

The deterministic run is the primary demo because it is fast and reproducible. The LLM segment is a bonus, not a dependency.

## The 3-minute script

### 0:00–0:25 — The problem

> "Most engineers can build a project but struggle to explain it. The usual advice is 'write a better post'. RepoStory treats the post as an evidence problem instead: every claim has to be traceable to the repository."

Show the repository root and `README.md`.

### 0:25–0:50 — Run the agent

```powershell
python agent.py --repo . --provider none --retrieval bm25
```

While it runs, point at the output:

- the tool trace (`[01] ok repo_overview`, `search_repo`, `knowledge_lookup`, …);
- the draft table: `v1 69/100` → `v2 100/100`;
- the final paths.

### 0:50–1:35 — The reflection loop

Open `reports/run_latest.md` and scroll to:

1. **Scorecard** — the per-dimension delta.
2. **Reflection trail** — which strategy produced each draft.
3. **Issues fixed by reflection** — `missing_ai_academy`, `missing_ciklum`, `missing_hashtags`, `missing_cta`.
4. **Tool trace** — arguments, observation, evidence IDs, latency.
5. **Evidence ledger** — `E1`, `E2`, … with `path:start-end`.

Say: "The first draft is deliberately incomplete. The critic catches what is missing, the revision engine maps each issue to an edit, and the score is recomputed. The LLM never decides whether the post is grounded."

### 1:35–2:05 — The post

Open `reports/linkedin_post.md`. Read the hook and the context paragraph. Point out that the numbers come from the index and the evaluation, not from the prompt.

### 2:05–2:35 — Evaluation

```powershell
python evaluate.py --repo . --retrieval bm25
```

Open `reports/evaluation.md`:

- Hit@1 / Hit@3 / Hit@5 / MRR for 14 labelled queries;
- the reflection-off vs reflection-on comparison across three angles;
- the limitations section.

Say: "Retrieval quality and post quality are measured separately. A fluent answer cannot hide bad evidence."

### 2:35–3:00 — LLM mode (optional)

```powershell
python agent.py --repo . --provider ollama --retrieval hybrid --allow-download
```

Explain that the LLM is a voice layer: it polishes the prose, but the deterministic critic still owns the facts. If the model is slow, say so — the scripted path is the fallback and the run notes record why.

Close on:

> "This is the AI Academy Engineering Track capstone at Ciklum. The repository analyses itself, so the post has to survive the same checks as any other project. Human review before publishing."

## If something goes wrong

| Symptom | What to do |
|---|---|
| Ollama is not running | Use `--provider none`; the deterministic path is the main demo |
| Dense model is not cached | Use `--retrieval bm25`; the run notes explain the fallback |
| A test fails | Show the failure; the evaluation report is the honest artefact |
| The score is not 100 | Read the remaining issues in the run report; that is the reflection working |

## What not to claim

- The agent does not publish to LinkedIn.
- The rubric is a heuristic, not a human editor.
- Hit@5 on 14 queries is a smoke test, not a benchmark.
- CPU inference with a 7B model is slow; the deterministic path is the default demo.
