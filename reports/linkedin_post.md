Most portfolio projects describe what they built. This one can explain itself.

RepoStory is a self-reflective repository analyst. It scans a codebase, retrieves the evidence that matters, drafts a LinkedIn post, scores that draft against a rubric, and rewrites it until the claims are grounded. The post you are reading was produced by the same loop it describes.

This is the final capstone of the AI Academy Engineering Track at Ciklum. It builds on my Module 4 RAG chatbot, which turned 78 lecture pages into 88 chunks with BGE embeddings, ChromaDB and hybrid retrieval. The capstone adds the missing layer: tool calling, self-critique and a measurable revision loop.

Under the hood, the pipeline has four stages. A structure-aware index splits Markdown by heading and Python by AST node, then stores the path, line range and heading with every chunk. A hybrid BM25 + embedding retrieval layer fuses keyword and vector candidates with reciprocal rank fusion. A tool registry gives the agent repository stats, file inspection, code search, context lookup, drafting, scoring and saving. The loop is plan, act, observe, reflect.

On this repository, the index covers 39 files and 412 chunks across 25 Python files (5,707 lines of code and tests). The agent exposes 11 tools and a 100-point rubric. The evaluation measures retrieval hit@3 and the rubric delta between the first draft and the final post; on 14 labelled queries, hit@1 is 64% and hit@3 is 100%, so "it looks good" is not the success criterion.

The main lesson: fluent prose is cheap; traceable prose is the hard part. A rubric makes self-review concrete, and retrieval evaluation separates a bad answer from bad evidence. The agent still needs a human before anything is published, but the reasoning is inspectable.

If you are building agentic systems, start with the evaluation, then earn the prose. I would be glad to compare notes.

#AIAcademy #Ciklum #AgenticAI #RAG #GenerativeAI
