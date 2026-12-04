# Evaluation

This harness measures two different things: whether the retriever finds the right evidence, and whether the reflection loop improves the post against the rubric. Keeping those measurements separate is deliberate: a fluent answer cannot hide bad retrieval.

## Setup

- Retrieval mode: `bm25`
- Retrieval queries: 14 (labelled with the expected file or concept)
- Post angles: technical, learning, launch
- Post evaluation mode: `scripted` (deterministic, so the reflection delta is isolated)

## Retrieval quality

| Query | Hit@1 | Hit@3 | MRR | First match |
|---|---|---|---|---|
| how does RepoStory implement BM25 and dense retrieval | no | yes | 0.33 | repopost/retrieval.py |
| how is the repository split into chunks | yes | yes | 1.00 | repopost/corpus.py |
| how is the post scored against a rubric | yes | yes | 1.00 | repopost/critic.py |
| what tools can the agent call | no | yes | 0.50 | repopost/tools.py |
| how does the agent loop plan act observe reflect | no | yes | 0.50 | repopost/agent.py |
| what is the AI Academy Ciklum context | yes | yes | 1.00 | corpus/context/ai_academy_ciklum.md |
| what did the predecessor RAG chatbot do | yes | yes | 1.00 | corpus/context/predecessor_rag_chatbot.md |
| how are secrets redacted before indexing | yes | yes | 1.00 | repopost/text.py |
| what does the evaluation measure | no | yes | 0.50 | README.md |
| how do I run the agent | yes | yes | 1.00 | DEMO.md |
| how is the LinkedIn post revised | yes | yes | 1.00 | repopost/critic.py |
| what is the architecture of the system | no | yes | 0.33 | README.md |
| how are embeddings used | yes | yes | 1.00 | repopost/retrieval.py |
| what are the limitations | yes | yes | 1.00 | corpus/context/predecessor_rag_chatbot.md |

| Metric | Value |
|---|---|
| Hit@1 | 64% |
| Hit@3 | 100% |
| Hit@5 | 100% |
| MRR | 0.798 |

## Post quality and reflection gain

| Angle | First draft | Final post | Delta | Issues before → after | Evidence coverage |
|---|---|---|---|---|---|
| technical | 69/100 | 100/100 | +31 | 6 → 0 | 100% |
| learning | 73/100 | 100/100 | +27 | 5 → 0 | 100% |
| launch | 78/100 | 100/100 | +22 | 4 → 0 | 100% |
| **Average** | **73.3/100** | **100/100** | **+26.7** | — | — |

With reflection **off**, the average score is **73.3/100**; with reflection **on**, it is **100/100**. The measured gain is **+26.7 points**.

### What reflection actually fixed

The first draft is technically grounded but omits the AI Academy @ Ciklum context, the predecessor RAG chatbot, hashtags and a closing prompt. The critic flags those as `missing_ai_academy`, `missing_ciklum`, `missing_hashtags` and `missing_cta`; the revision engine adds them from the evidence ledger and re-scores.

## Grounding audit

| Angle | Final score | Remaining issues | Evidence coverage |
|---|---|---|---|
| technical | 100/100 | 0 issue(s) | 100% |
| learning | 100/100 | 0 issue(s) | 100% |
| launch | 100/100 | 0 issue(s) | 100% |

## Limitations

- The rubric is a heuristic, not a human editor. It rewards traceable claims and brief compliance; it cannot judge whether the post is genuinely interesting.
- The retrieval labels are small and hand-written. Hit@5 on 14 queries is a smoke test, not a benchmark.
- The evaluation runs in `scripted` mode to isolate reflection. The LLM-assisted run is reported separately because generation is non-deterministic and CPU-bound.
- The agent does not publish to LinkedIn. A human reviews the post before it leaves the repository.

## Reproduce

```powershell
python evaluate.py --repo . --retrieval hybrid
```
