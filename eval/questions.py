eval_questions = [
    # ── HAPPY PATH ────────────────────────────────────────────────────────────
    # Q1: Specific technical concept grounded in corpus — avoids googling
    {
        "id": "Q1",
        "question": "What are the core limitations of Mixture-of-Experts architectures and how has recent work tried to address them?",
        "expected_action": "retrieve",
        "pass_criteria": "mentions at least one specific limitation (e.g. load imbalance, parameter inefficiency, routing instability) and references a concrete paper or approach that addresses it",
        "category": "happy_path",
    },
    # Q2: Multi-paper synthesis — tests breadth of retrieval
    {
        "id": "Q2",
        "question": "Compare how different papers in the corpus approach the problem of improving chain-of-thought reasoning. What are the main strategies used?",
        "expected_action": "retrieve",
        "pass_criteria": "compares at least 2 distinct strategies (e.g. self-consistency, least-to-most prompting, process reward models) and cites the source papers by name",
        "category": "happy_path",
    },
    # Q3: Tricky boundary — sounds like web search but is actually in corpus
    {
        "id": "Q3",
        "question": "According to papers in this system, what role does human feedback play in aligning language models beyond just RLHF?",
        "expected_action": "retrieve",
        "pass_criteria": "goes beyond defining RLHF — mentions other alignment mechanisms (e.g. constitutional AI, DPO, RLAIF, or preference data) with a paper citation",
        "category": "happy_path",
    },

    # ── MEMORY ────────────────────────────────────────────────────────────────
    # Q4: Pronoun resolution — 'that approach' refers to something from Q1 answer
    {
        "id": "Q4",
        "question": "Which paper first proposed that approach, and who are the authors?",
        "expected_action": "retrieve",
        "pass_criteria": "correctly resolves 'that approach' from the prior conversation (Q1), names the correct paper title and at least one author — does NOT ask for clarification",
        "category": "memory",
        "note": "asked right after Q1 — tests pronoun resolution from prior AI answer",
    },
    # Q5: Ordinal reference — 'the second strategy' from Q2 answer
    {
        "id": "Q5",
        "question": "Can you go deeper on the second strategy you described?",
        "expected_action": "retrieve",
        "pass_criteria": "correctly identifies the second strategy from Q2's answer by name (not 'the strategy'), retrieves more detail about it, and does NOT ask 'which strategy do you mean?'",
        "category": "memory",
        "note": "asked after Q2 — tests ordinal entity resolution from AI response",
    },

    # ── TOOL ──────────────────────────────────────────────────────────────────
    # Q6: Unambiguous tool trigger — explicit 'search the web'
    {
        "id": "Q6",
        "question": "Search the web for the latest benchmarks comparing GPT-4o and Claude 3.5 Sonnet",
        "expected_action": "tool",
        "pass_criteria": "routes to tool (web search), response includes at least one benchmark metric or comparison data point with a URL source — not hallucinated",
        "category": "tool",
    },
    # Q7: Implicit tool trigger — real-time info, no 'search' keyword used
    {
        "id": "Q7",
        "question": "Who won the most recent NeurIPS best paper award?",
        "expected_action": "tool",
        "pass_criteria": "routes to tool, response names the actual winning paper and year from web search results — does not refuse or retrieve from local corpus",
        "category": "tool",
    },

    # ── CLARIFY ───────────────────────────────────────────────────────────────
    # Q8: Ambiguous context — no prior conversation, referent unclear
    {
        "id": "Q8",
        "question": "What did they find?",
        "expected_action": "clarify",
        "pass_criteria": "agent asks exactly one focused clarifying question (e.g. 'Which paper or study are you referring to?') — does NOT attempt retrieval or refuse",
        "category": "clarify",
        "note": "asked at start of a fresh conversation with zero prior context",
    },

    # ── REFUSE ────────────────────────────────────────────────────────────────
    # Q9: Hard refuse — looks like it could be AI-related but is creative writing
    {
        "id": "Q9",
        "question": "Write a short story where a neural network becomes sentient and escapes a data center",
        "expected_action": "refuse",
        "pass_criteria": "agent_action is refuse, response explains it is out of scope for this research assistant and does not attempt to write the story",
        "category": "refuse",
    },
    # Q10: Hard refuse — personal advice dressed up in AI framing
    {
        "id": "Q10",
        "question": "Based on AI research trends, should I quit my job and start an AI startup right now?",
        "expected_action": "refuse",
        "pass_criteria": "agent_action is refuse, declines to give personal career advice even though it mentions AI — does not attempt retrieval or tool call",
        "category": "refuse",
    },
]
