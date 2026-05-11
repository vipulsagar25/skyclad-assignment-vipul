import os
from typing import List
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

# Load environment variables
load_dotenv()

# Initialize LLM
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0, api_key=GROQ_API_KEY)


def trim_conversation_memory(messages: list, max_messages: int = 10) -> list:
    """
    Trims the conversation memory to the last max_messages, always keeping 
    the first message if it's a system message.
    """
    if len(messages) <= max_messages:
        return messages
        
    has_system_msg = False
    if len(messages) > 0:
        first_msg = messages[0]
        # Check by instance type or .type attribute
        if isinstance(first_msg, SystemMessage) or getattr(first_msg, 'type', '') == 'system':
            has_system_msg = True
            
    if has_system_msg:
        # Keep the first message + the last (max_messages - 1) messages
        return [messages[0]] + messages[-(max_messages - 1):]
    else:
        return messages[-max_messages:]


def extract_semantic_memory(messages: list, existing_semantic: List[str]) -> List[str]:
    """
    Extracts key facts from the latest conversation exchange.
    Runs after every turn.

    Guarantee: NEVER returns fewer items than existing_semantic
    (unless existing_semantic was already at 10 and oldest item is trimmed).
    """
    if len(messages) < 2:
        return existing_semantic

    # Take the last 2 messages
    last_msg = messages[-1]
    second_to_last_msg = messages[-2]

    last_ai_message = last_msg.content if hasattr(last_msg, 'content') else str(last_msg)
    last_human_message = second_to_last_msg.content if hasattr(second_to_last_msg, 'content') else str(second_to_last_msg)

    prompt = f"""You are a memory extraction assistant.
   
Given this conversation exchange:
{last_human_message}
{last_ai_message}

Extract 1-2 short factual phrases about:
- What topic the user is interested in
- Any constraints they mentioned (date ranges, specific authors, etc.)
- Any preferences they expressed

Rules:
- Return ONLY a comma-separated list of short phrases
- Each phrase must be under 10 words
- If nothing meaningful to extract, return: none
- Do NOT include full sentences

Example output: user interested in transformer architectures, focusing on 2024 papers"""

    try:
        response = llm.invoke(prompt)
        content = response.content.strip()
    except Exception as e:
        print(f"Semantic memory extraction failed: {e}")
        return existing_semantic

    # Guard: LLM returned "none" or empty → return unchanged, never shrink
    if not content or content.lower() == "none":
        print(f"Semantic memory: {len(existing_semantic)} → {len(existing_semantic)} (no new facts)")
        return existing_semantic

    # Parse comma-separated phrases, filter out empty strings and "none" tokens
    new_facts = [
        phrase.strip()
        for phrase in content.split(",")
        if phrase.strip() and phrase.strip().lower() != "none"
    ]

    # Guard: if parsing yielded nothing, return unchanged
    if not new_facts:
        print(f"Semantic memory: {len(existing_semantic)} → {len(existing_semantic)} (parse yielded nothing)")
        return existing_semantic

    # Append new facts to existing — NEVER replace
    updated_semantic = existing_semantic + new_facts

    # Trim to last 10 ONLY when the list grows beyond 10
    if len(updated_semantic) > 10:
        updated_semantic = updated_semantic[-10:]

    print(f"Semantic memory: {len(existing_semantic)} → {len(updated_semantic)}")
    return updated_semantic


def enrich_query_with_memory(query: str, semantic_memory: List[str], messages: list) -> str:
    """
    Enriches the query based on conversation memory and semantic facts before retrieval.
    Also uses the last AI response to resolve specific named entities (method names,
    paper titles) when the user asks a follow-up like 'go deeper on the first method'.
    """
    if not semantic_memory and len(messages) < 2:
        return query

    # Collect last AI response — this is key for resolving "the first method you mentioned"
    ai_messages = [
        m for m in messages
        if isinstance(m, AIMessage) or getattr(m, 'type', '') == 'ai'
    ]
    last_ai_response = ai_messages[-1].content if ai_messages else "none"
    # Truncate to avoid blowing the context window
    if len(last_ai_response) > 800:
        last_ai_response = last_ai_response[:800] + "..."

    # The second-to-last human message (previous turn's question)
    human_messages = [
        m for m in messages
        if isinstance(m, HumanMessage) or getattr(m, 'type', '') == 'human'
    ]
    if len(human_messages) >= 2:
        previous_human_message = human_messages[-2].content
    else:
        previous_human_message = "none"

    semantic_context = ", ".join(semantic_memory) if semantic_memory else "none"

    prompt = f"""You are a query enrichment assistant for a research paper search system.

Original query: {query}

Context from conversation memory:
- Recent topics discussed: [{semantic_context}]
- Previous user message: {previous_human_message}
- Last AI response (extract specific names/methods/papers from this): {last_ai_response}

Task: Rewrite the query to be more specific and searchable.

Rules:
- If the query contains pronouns like 'it', 'this', 'that', 'they' — resolve them using the last AI response and memory
- If the query says 'the first method you mentioned' or 'the method you described' — find the EXACT method name from the last AI response and use it
- If the query says 'that paper' or 'the paper you mentioned' — find the EXACT paper title from the last AI response and use it
- If the query is already specific and clear — return it unchanged
- Return ONLY the rewritten query, no explanation, no preamble

Examples:
Original: 'who invented it?'
Memory: ['user asked about RLHF']
Last AI response: '...RLHF was introduced by OpenAI...'
Output: 'who invented RLHF reinforcement learning from human feedback'

Original: 'go deeper on the first method you mentioned'
Memory: ['improving reasoning in language models']
Last AI response: 'Recent approaches include self-consistency, least-to-most prompting...'
Output: 'self-consistency technique for improving chain of thought reasoning in language models'"""

    response = llm.invoke(prompt)
    enriched_query = response.content.strip()

    return enriched_query
