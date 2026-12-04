# AI Academy Engineering Track at Ciklum — capstone context

## The programme

The AI Academy Engineering Track at Ciklum is a hands-on programme for engineers who want to build applied AI systems rather than only study them. The track moves from data preparation and retrieval-augmented generation (RAG) to agentic behaviour: reasoning, tool calling, self-reflection, evaluation and communication of the result.

The final assignment is a capstone. It asks for a working AI-agentic system that addresses a real problem for the author, their team, or the wider Ciklum community. The brief explicitly lists the components that should be covered:

- data preparation and contextualisation;
- a RAG pipeline for information retrieval;
- reasoning and self-reflection;
- tool-calling mechanisms that let the agent take meaningful actions;
- evaluation that measures accuracy, relevance and clarity;
- a demo video and a public GitHub repository with a README and an `architecture.mmd` file.

The brief's example is a LinkedIn agent that writes a post explaining what the agent does, how it was built, and its context as part of the AI Academy @ Ciklum. That example is a communication layer on top of the engineering work, not a replacement for it.

## What this capstone is

This capstone is **RepoStory**, a self-reflective repository-to-LinkedIn agent. It reads a code repository, retrieves the evidence that matters, drafts a LinkedIn post about the project, scores the draft against a rubric, and rewrites it until the claims are grounded.

The project is deliberately self-referential: the repository it analyses by default is its own. The generated post therefore has to survive the same evidence checks that the agent applies to any other repository. That makes the demo honest: the agent cannot claim a feature that is not in the code or the documentation.

## Why this problem

Engineers often have strong projects but weak project narratives. A README lists files; a LinkedIn post has to explain why the work matters, what was hard, and what was learned. The gap is usually not writing ability but evidence selection: which facts are worth mentioning, and which claims can be supported.

RepoStory treats the post as an evidence-backed artefact. Every number, tool and context claim is linked to a retrieved chunk. The agent's job is to select, compress and communicate — not to invent.

## Ciklum context

Ciklum is a global engineering and technology company with a strong community of practitioners. The AI Academy is part of that community: it gives engineers a structured way to move from prototypes to systems that can be inspected, evaluated and explained. This capstone is submitted in that spirit — a small, complete system with a visible trace, not a black-box demo.

## The build in one paragraph

RepoStory is written in Python. It indexes a repository with structure-aware chunking (Markdown headings, Python AST nodes, line windows), retrieves evidence with BM25 and optional BGE embeddings fused by reciprocal rank fusion, exposes a tool registry for repository statistics, file inspection, code search, context lookup, drafting, scoring and saving, and runs a plan → act → observe → reflect loop. A deterministic 100-point rubric checks grounding, relevance, completeness, clarity, formatting and professionalism. The revision engine turns the rubric's issue codes into targeted edits. An evaluation harness measures retrieval hit rates and the score delta between the first draft and the final post.

## Deliverables

- Public GitHub repository with source code, README and `architecture.mmd`.
- A generated LinkedIn post explaining what the agent does, how it was built, and its AI Academy @ Ciklum context.
- A run report with the tool trace, evidence ledger and before/after scores.
- An evaluation report with retrieval metrics and the reflection gain.
- A demo script for a short screen recording.
