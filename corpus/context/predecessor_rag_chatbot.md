# Predecessor project — the Module 4 RAG chatbot

The capstone builds directly on the Module 4 RAG chatbot. That project is public at:

<https://github.com/imfaber/rag-chatbot>

## What it does

The Module 4 chatbot answers questions over four AI Academy lecture decks. It extracts text from PDFs (including scanned pages), chunks the text semantically, embeds the chunks, stores them in ChromaDB, retrieves with hybrid dense + BM25 search, and asks a local or hosted LLM to answer with citations.

## Data preparation

- Four lecture decks: RAG Intro, Databases for GenAI, Productized & Enterprise RAG, and Architecture & Design Patterns.
- 78 PDF pages in total; 25 pages needed OCR.
- PyMuPDF text blocks are grouped by vertical position so comparison tables keep their rows and columns.
- Two-column slides such as "Do's | Don'ts" are emitted as separate source units with the slide title repeated.
- Pages with little extractable text are rendered and passed to RapidOCR.
- The final index contains 88 chunks built with `BAAI/bge-base-en-v1.5`.

## Retrieval and generation

- Semantic chunking with contextual headers: deck title, slide number and section.
- BGE embeddings with the query instruction applied to queries only.
- ChromaDB persistent collection with cosine distance.
- Hybrid dense + BM25 retrieval fused with weighted reciprocal rank fusion.
- Guards: title/section boost, Do's/Don'ts polarity filter, near-duplicate checklist suppression, neighbour-slide expansion and quiz-slide down-weighting.
- Generation providers: OpenAI, Ollama, llama.cpp, and a deterministic extractive fallback.
- The prompt requires answers to come only from numbered passages and citations in `[n]` form.

## Results

The test suite covers five questions. The final run used `ollama/qwen2.5:7b` over 88 chunks and answered 5/5 with citations, in roughly 25–80 seconds per question on CPU. Retrieval itself is sub-second after the embedding model is loaded.

The five questions were:

1. What are the production "Do's" for RAG?
2. What is the difference between standard retrieval and the ColPali approach?
3. Why is hybrid search better than vector-only search?
4. What are the three main chunking strategies, and when should each be used?
5. What are the main limitations and common challenges of RAG systems?

## Limitations

- CPU generation is slow with a 7B model.
- PDF extraction is heuristic; unusual layouts may need manual checks.
- No audio or video recordings were supplied, so the index is PDF-only.
- The optional reranker is disabled by default because it hurt two of the five test questions.
- The project is a chatbot: it retrieves and answers, but it does not plan, call tools, critique its own output or measure a revision loop.

## What the capstone adds

RepoStory keeps the retrieval discipline and adds the agentic layer:

- a tool registry with repository statistics, file inspection, code search, context lookup, drafting, scoring and saving;
- a plan → act → observe → reflect loop with a visible tool trace;
- a deterministic 100-point rubric for grounding, relevance, completeness, clarity, formatting and professionalism;
- a revision engine that turns issue codes into targeted edits;
- an evaluation harness that measures retrieval hit rates and the score delta from reflection;
- a LinkedIn post generator that uses the repository itself as the evidence base.

The predecessor proves the RAG foundation. The capstone proves what happens when retrieval is placed inside a loop that can act, check itself and improve.
