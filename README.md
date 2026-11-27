# semcache-gateway

OpenAI-compatible proxy that embeds incoming prompts and checks for semantically similar past requests via vector search. On a match above the similarity threshold, it returns the cached response instantly and skips the LLM call entirely.
