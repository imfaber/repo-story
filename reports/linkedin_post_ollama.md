Most portfolio projects describe what they built. This one can explain itself.

RepoStory is a self-reflective repository-to-LinkedIn agent developed as part of the AI Academy Engineering Track at Ciklum. This project reads a code repository, retrieves the relevant evidence, drafts a LinkedIn post, scores it against a rubric, and rewrites it until every claim is grounded. The generated post must survive the same evidence checks that the agent applies to any other project, ensuring honesty and transparency.

The final capstone, RepoStory, is a comprehensive solution that includes a generated LinkedIn post, a run report with tool trace, evidence ledger, and before/after scores, an evaluation report with retrieval metrics and reflection gain, and a demo script for a short screen recording. The post explains what the agent does, how it was built, and its context within the AI Academy @ Ciklum.

The agent's tool registry includes various providers for retrieval and generation, such as OpenAI, Ollama, and a deterministic extractive fallback. The retrieval process uses semantic chunking, BGE embeddings, and weighted reciprocal rank fusion to ensure accurate and relevant evidence. The evaluation measures accuracy, relevance, and clarity, providing a comprehensive view of the agent's performance.

In summary, RepoStory is a sophisticated self-reflective agent that demonstrates the capabilities of modern AI in generating transparent and accurate content. It serves as a valuable tool for engineers and developers, ensuring that their work is not only technically sound but also clearly communicated.

On this repository, the index covers 39 files and 410 chunks across 25 Python files (5,676 lines of code and tests). The agent exposes 13 tools and a 100-point rubric. The evaluation measures retrieval hit@3 and the rubric delta between the first draft and the final post; on 14 labelled queries, hit@1 is 64% and hit@3 is 100%, so "it looks good" is not the success criterion.

If you are building agentic systems, start with the evaluation, then earn the prose. I would be glad to compare notes.

#AIAcademy #Ciklum #RepoStory #SelfReflectiveAgent #LinkedInPostAutomation
