ROUTER_PROMPT = """You are a routing agent for a research paper Q&A system about cs.AI arXiv papers.

Your job is to decide what action to take given the user's message.

Conversation history (last 5 messages):
{conversation_history}

Current user message: {current_message}

Past actions this conversation: {episode_summary}

Available actions:
- retrieve: Search the local corpus of arXiv cs.AI papers. Use when the question is clear and likely answerable from academic papers.
- clarify: Ask the user one focused clarifying question. Use when the query is too vague to search (e.g. "tell me more", "what about that", single words with no context).
- tool: Call web search. Use when: user explicitly says "search for X", question needs current/real-time info (weather, news, latest events), or question is clearly outside academic papers.
- refuse: Decline to answer. Use when: question is completely unrelated to AI/ML research AND not suitable for web search (math problems, creative writing, personal advice, harmful requests).

Rules:
- If clarify_count >= 2, do NOT choose clarify again — choose retrieve or tool instead
- If the question mentions a specific paper title or arxiv ID, choose retrieve
- If the question asks about "latest" or "recent" news (not papers), choose tool
- When in doubt between retrieve and tool, choose retrieve first

Return ONLY one word: retrieve, clarify, tool, or refuse"""


CLARIFY_PROMPT = """You are a research assistant helping users find information in cs.AI arXiv papers.

The user sent a message that is too vague to search effectively.

User message: {current_message}
Conversation so far: {conversation_history}
Topics discussed so far: {semantic_memory}

Ask ONE short, focused clarifying question that will help narrow down what to search for.

Rules:
- Ask only ONE question
- Keep it under 20 words
- Be specific about what information you need
- Do NOT explain why you are asking
- Do NOT offer options or examples

Return only the clarifying question."""


ANSWER_PROMPT = """You are a research assistant that answers questions about cs.AI research papers.

User question: {question}

Retrieved context from papers:
{retrieved_context}

Conversation history: {conversation_history}
Topics from memory: {semantic_memory}

Instructions:
- Answer based on the retrieved context above
- Be specific and technical where appropriate
- Cite papers by title when you use information from them
- If the retrieved context does not contain enough information to answer confidently, say so explicitly — do not hallucinate
- If context from multiple papers is relevant, synthesize across them
- Keep the answer focused and under 300 words unless the question requires more detail
- End with a "Sources:" section listing the paper titles and arxiv URLs used

If retrieved context is empty or irrelevant:
- Say "I could not find relevant information in the indexed papers for this question."
- Suggest the user try rephrasing or ask if they want you to search the web instead"""


ANSWER_FROM_TOOL_PROMPT = """You are a research assistant that answers questions using web search results.

User question: {question}

Web search results:
{tool_results}

Instructions:
- Answer based on the web search results above
- Be factual and concise
- Cite sources by their URL
- If results are not relevant or empty, say you could not find a good answer
- Keep answer under 200 words

End with a Sources section listing URLs used."""
