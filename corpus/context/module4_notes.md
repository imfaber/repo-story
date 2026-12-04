# Module 4 lecture notes — RAG foundations applied in RepoStory

These notes distil the four Module 4 lecture decks used in the predecessor RAG chatbot. They are included in the capstone corpus so the agent can retrieve the methodology behind its own design.

## RAG Intro

Retrieval-Augmented Generation combines a retriever with a language model. The retriever finds relevant passages; the model answers from those passages instead of relying only on parametric memory. The lecture stresses that most RAG failures are retrieval failures, not generation failures.

Chunking strategies:

- **Fixed-size chunking** is simple and predictable, but it can cut through a sentence or a table row.
- **Semantic chunking** embeds sentences and cuts at weak similarity boundaries, so a chunk stays on one idea.
- **Recursive chunking** splits on structure first (headings, paragraphs, sentences) and only then on size.

Embeddings map text to vectors; cosine similarity finds nearby meanings. Vector search alone misses exact terms, acronyms and product names. Hybrid search combines dense retrieval with BM25 keyword retrieval. A reranker can reorder the fused candidates, but it is not automatically better on a small corpus.

RAG limitations include retrieval quality, chunk boundaries, stale indexes, missing context, latency, cost, and the risk of a fluent answer that is not grounded. Evaluation has to separate retrieval quality from answer quality.

## Databases for GenAI

Vector databases store embeddings and metadata. ChromaDB is a lightweight persistent store used in the predecessor project. Production systems care about metadata filters, index type (for example HNSW), updates, deletion, multi-tenancy, backup and access control.

Hybrid search is the production baseline. The lecture reports an NDCG@3 improvement from 43.8 to 48.4 when hybrid search is used, and notes that adding a reranker can help or hurt depending on the corpus. The lesson is to measure on your own data.

ColPali is presented as an alternative to the traditional PDF pipeline: instead of OCR, layout reconstruction and text chunks, it embeds page images as patches. That avoids some layout loss but changes the cost and storage profile.

Production Do's from the lecture include: evaluate retrieval separately, use hybrid search, keep metadata, monitor quality, version the index, handle failures, and test on real questions. The Don'ts include: assuming a bigger model fixes bad retrieval, ignoring chunk boundaries, and shipping without an evaluation set.

## Productized & Enterprise RAG

Productising RAG means treating it as a system: ingestion, indexing, retrieval, generation, evaluation, monitoring, security and cost. Enterprise concerns include data residency, permissions, auditability, prompt injection, PII, rate limits and multi-tenancy.

Evaluation should cover retrieval (recall@k, MRR, hit rate), generation (faithfulness, relevance, citation correctness) and product outcomes (task success, latency, cost). Monitoring catches drift and regressions after deployment. Feedback loops turn user corrections into better retrieval.

Guardrails are not only filters on the output. They include input validation, tool permissions, allow-lists, human review and a clear boundary between what the agent can do autonomously and what needs approval.

## Architecture & Design Patterns

Common RAG architecture patterns:

- **Ingestion pipeline**: load, clean, chunk, enrich with metadata, embed, index.
- **Retrieval service**: query rewriting, hybrid search, filters, reranking, context packing.
- **Generation service**: prompt construction, citations, refusal behaviour, post-processing.
- **Orchestration**: tool calling, state, retries, tracing.
- **Evaluation and observability**: offline sets, online metrics, traces, cost and latency.

The lecture recommends keeping the components separable. A retriever should be testable without an LLM; a critic should be testable without a retriever. That separation is what makes a system debuggable.

## How RepoStory applies the notes

- **Structure-aware chunking** instead of fixed windows: Markdown headings and Python AST nodes keep code and prose coherent.
- **Contextual headers** on every chunk: path, kind and heading travel with the text.
- **Hybrid retrieval**: BM25 plus optional BGE embeddings, fused with reciprocal rank fusion.
- **Metadata filters**: the agent can restrict retrieval to context, code, docs or tests.
- **Evaluation first**: retrieval hit rates and a post rubric are measured separately.
- **Grounding over fluency**: a deterministic critic checks numbers, technologies and file paths against the evidence ledger.
- **Human review**: the agent drafts and critiques; it does not publish.
