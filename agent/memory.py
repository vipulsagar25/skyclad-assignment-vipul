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

    response = llm.invoke(prompt)
    content = response.content.strip()
    
    if content.lower() == "none" or not content:
        return existing_semantic
        
    # Parse comma-separated phrases
    new_facts = [phrase.strip() for phrase in content.split(",") if phrase.strip()]
    
    updated_semantic = existing_semantic + new_facts
    # Keep only the last 10 facts total
    return updated_semantic[-10:]


def enrich_query_with_memory(query: str, semantic_memory: List[str], messages: list) -> str:
    """
    Enriches the query based on conversation memory and semantic facts before retrieval.
    """
    if not semantic_memory and len(messages) < 2:
        return query
        
    # Find the second to last human message
    human_messages = [
        m for m in messages 
        if isinstance(m, HumanMessage) or getattr(m, 'type', '') == 'human'
    ]
    
    # Assuming the LAST human message in 'messages' is the current query itself,
    # the one before that is the last user message from the previous turn.
    if len(human_messages) >= 2:
        second_to_last_human_message = human_messages[-2].content
    else:
        second_to_last_human_message = "none"
        
    semantic_context = ", ".join(semantic_memory) if semantic_memory else "none"

    prompt = f"""You are a query enrichment assistant for a research paper search system.
   
Original query: {query}

Context from conversation memory:
- Recent topics discussed: [{semantic_context}]
- Last user message before this: {second_to_last_human_message}

Task: Rewrite the query to be more specific and searchable.

Rules:
- If the query contains pronouns like 'it', 'this', 'that', 'they' — resolve them using memory
- If the query is already specific and clear — return it unchanged
- If the query is a follow-up like 'tell me more' or 'go deeper' — expand it using memory context
- Return ONLY the rewritten query, nothing else
- Do NOT add explanation or preamble

Example:
Original: 'who invented it?'
Memory: ['user asked about RLHF', 'discussing OpenAI papers']
Output: 'who invented RLHF reinforcement learning from human feedback'"""

    response = llm.invoke(prompt)
    enriched_query = response.content.strip()
    
    return enriched_query
