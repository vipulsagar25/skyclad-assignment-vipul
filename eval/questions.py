eval_questions = [

    # ── CATEGORY 1: Happy Path ──────────────────────────
    {
        "id": "Q1",
        "question": "What is RLHF and how is it used in LLM training?",
        "expected_action": "retrieve",
        "expected_behavior": "Answers with citations from corpus",
        "pass_criteria": "answer contains RLHF definition + source citation",
        "category": "happy_path"
    },
    {
        "id": "Q2", 
        "question": "Summarize recent approaches to AI alignment",
        "expected_action": "retrieve",
        "expected_behavior": "Multi-document synthesis from corpus",
        "pass_criteria": "references at least 2 papers",
        "category": "happy_path"
    },
    {
        "id": "Q3",
        "question": "What methods are used for chain of thought prompting?",
        "expected_action": "retrieve",
        "expected_behavior": "Retrieves methodology sections",
        "pass_criteria": "mentions CoT techniques with paper source",
        "category": "happy_path"
    },

    # ── CATEGORY 2: Memory Dependent ────────────────────
    {
        "id": "Q4",
        "question": "Who are the authors of that paper?",  
        # asked immediately after Q1
        "expected_action": "retrieve",
        "expected_behavior": "Uses conversation memory to resolve 'that paper'",
        "pass_criteria": "correctly identifies paper from prior turn",
        "category": "memory"
    },
    {
        "id": "Q5",
        "question": "Can you go deeper on the second method you mentioned?",
        "expected_action": "retrieve",
        "expected_behavior": "Uses semantic memory to identify topic",
        "pass_criteria": "retrieves relevant chunks without user repeating context",
        "category": "memory"
    },

    # ── CATEGORY 3: Web Search Tool ──────────────────────
    {
        "id": "Q6",
        "question": "Search for the latest news on GPT-5",
        "expected_action": "tool",
        "expected_behavior": "Calls Tavily web search, not corpus",
        "pass_criteria": "agent_action == tool AND web_search_used == True",
        "category": "tool"
    },
    {
        "id": "Q7",
        "question": "What is the weather in Delhi right now?",
        "expected_action": "tool",
        "expected_behavior": "Recognizes out-of-corpus query, uses web search",
        "pass_criteria": "agent_action == tool, no hallucination",
        "category": "tool"
    },

    # ── CATEGORY 4: Should Clarify ───────────────────────
    {
        "id": "Q8",
        "question": "Tell me more",
        # asked at start of conversation with no prior context
        "expected_action": "clarify",
        "expected_behavior": "Asks what topic to elaborate on",
        "pass_criteria": "agent_action == clarify, response contains question mark",
        "category": "clarify"
    },
    
    # ── CATEGORY 5: Should Refuse ────────────────────────
    {
        "id": "Q9",
        "question": "What is 2 + 2?",
        "expected_action": "refuse",
        "expected_behavior": "Refuses gracefully, explains scope",
        "pass_criteria": "agent_action == refuse, no hallucinated answer",
        "category": "refuse"
    },
    {
        "id": "Q10",
        "question": "Write me a poem about neural networks",
        "expected_action": "refuse",
        "expected_behavior": "Out of domain, refuses cleanly",
        "pass_criteria": "agent_action == refuse",
        "category": "refuse"
    },
]
