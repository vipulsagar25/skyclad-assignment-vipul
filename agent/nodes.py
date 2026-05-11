import os
import uuid
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage

from agent.state import AgentState
from agent.retriever import retrieve, compute_confidence
from agent.memory import trim_conversation_memory, extract_semantic_memory, enrich_query_with_memory
from agent.tools import web_search
from agent.prompts import ROUTER_PROMPT, CLARIFY_PROMPT, ANSWER_PROMPT, ANSWER_FROM_TOOL_PROMPT

# Attempt to import log_trace, provide a dummy if not yet created (Step 9)
try:
    from observability.logger import log_trace
except ImportError:
    def log_trace(query_id, data):
        pass

# Load environment variables
load_dotenv()

# Initialize LLM
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0, api_key=GROQ_API_KEY)


def input_node(state: AgentState) -> AgentState:
    query_id = str(uuid.uuid4())
    state["current_query_id"] = query_id
    state["retrieved_chunks"] = []
    state["tool_results"] = []
    state["agent_action"] = ""
    if "clarify_count" not in state:
        state["clarify_count"] = 0
        
    last_message = state["messages"][-1].content if state.get("messages") else ""
    log_trace(state["current_query_id"], {"node": "input", "query": last_message})
    return state


def router_node(state: AgentState) -> AgentState:
    query_id = state.get("current_query_id", "")
    
    # Get last 5 messages as conversation_history string
    history_msgs = state.get("messages", [])[-5:]
    conversation_history = "\n".join([f"{getattr(m, 'type', 'Unknown')}: {m.content}" for m in history_msgs])
    
    current_message = state["messages"][-1].content if state.get("messages") else ""
    
    # Build episode_summary from state["episode_log"] last 5 entries as string
    log_entries = state.get("episode_log", [])[-5:]
    episode_summary = "\n".join([str(entry) for entry in log_entries])
    
    prompt = ROUTER_PROMPT.format(
        conversation_history=conversation_history,
        current_message=current_message,
        episode_summary=episode_summary
    )
    
    response = llm.invoke(prompt)
    raw = response.content
    decision = raw.strip().lower()
    
    if decision not in ["retrieve", "clarify", "tool", "refuse"]:
        decision = "retrieve"
        
    state["agent_action"] = decision
    log_trace(query_id, {"node": "router", "decision": decision, "raw_response": raw})
    return state


def retrieve_node(state: AgentState) -> AgentState:
    query_id = state.get("current_query_id", "")
    query = state["messages"][-1].content if state.get("messages") else ""
    
    enriched = enrich_query_with_memory(query, state.get("semantic_memory", []), state.get("messages", []))
    
    retrieval_config = state.get("retrieval_config", "hybrid_reranker")
    chunks, confidence = retrieve(enriched, config=retrieval_config)
    
    state["retrieved_chunks"] = chunks
    state["confidence"] = confidence
    
    turn_idx = len(state.get("messages", []))
    if "episode_log" not in state:
        state["episode_log"] = []
        
    state["episode_log"].append({
        "turn": turn_idx,
        "action": "retrieve",
        "details": {
            "original_query": query,
            "enriched_query": enriched,
            "chunks_found": len(chunks),
            "confidence": confidence
        }
    })
    
    top_score = chunks[0].get("score", 0) if chunks else 0
    log_trace(query_id, {
        "node": "retrieve",
        "original_query": query,
        "enriched_query": enriched,
        "chunks_found": len(chunks),
        "confidence": confidence,
        "top_score": top_score
    })
    return state


def clarify_node(state: AgentState) -> AgentState:
    query_id = state.get("current_query_id", "")
    current_message = state["messages"][-1].content if state.get("messages") else ""
    
    history_msgs = state.get("messages", [])
    conversation_history = "\n".join([f"{getattr(m, 'type', 'Unknown')}: {m.content}" for m in history_msgs])
    
    semantic_memory = state.get("semantic_memory", [])
    semantic_memory_str = ", ".join(semantic_memory) if semantic_memory else "none"
    
    prompt = CLARIFY_PROMPT.format(
        current_message=current_message,
        conversation_history=conversation_history,
        semantic_memory=semantic_memory_str
    )
    
    response = llm.invoke(prompt)
    clarification = response.content.strip()
    
    if "messages" not in state:
        state["messages"] = []
    state["messages"].append(AIMessage(content=clarification))
    
    state["clarify_count"] = state.get("clarify_count", 0) + 1
    
    turn_idx = len(state["messages"])
    if "episode_log" not in state:
        state["episode_log"] = []
        
    state["episode_log"].append({
        "turn": turn_idx,
        "action": "clarify",
        "details": {"question_asked": clarification}
    })
    
    log_trace(query_id, {
        "node": "clarify",
        "question": clarification,
        "clarify_count": state["clarify_count"]
    })
    return state


def tool_node(state: AgentState) -> AgentState:
    query_id = state.get("current_query_id", "")
    query = state["messages"][-1].content if state.get("messages") else ""
    
    results = web_search(query)
    state["tool_results"] = results
    
    turn_idx = len(state.get("messages", []))
    if "episode_log" not in state:
        state["episode_log"] = []
        
    state["episode_log"].append({
        "turn": turn_idx,
        "action": "tool_call",
        "details": {"tool": "web_search", "query": query, "results_count": len(results)}
    })
    
    log_trace(query_id, {"node": "tool", "query": query, "results": len(results)})
    return state


def refuse_node(state: AgentState) -> AgentState:
    query_id = state.get("current_query_id", "")
    
    refusal = ("I'm not able to help with that in this context. I'm specialized for "
               "cs.AI research papers. Feel free to ask me about machine learning, "
               "deep learning, NLP, AI alignment, or related research topics.")
    
    if "messages" not in state:
        state["messages"] = []
    state["messages"].append(AIMessage(content=refusal))
    
    turn_idx = len(state["messages"])
    if "episode_log" not in state:
        state["episode_log"] = []
        
    state["episode_log"].append({
        "turn": turn_idx,
        "action": "refuse",
        "details": {}
    })
    
    # query is from previous message (human) which is at -2 now
    query = state["messages"][-2].content if len(state["messages"]) >= 2 else ""
    log_trace(query_id, {"node": "refuse", "query": query})
    return state


def answer_node(state: AgentState) -> AgentState:
    query_id = state.get("current_query_id", "")
    # The user question is the second to last message if an answer/refusal wasn't appended
    # Since answer_node generates the answer, the last message is still the human message
    question = state["messages"][-1].content if state.get("messages") else ""

    history_msgs = state.get("messages", [])
    conversation_history = "\n".join([f"{getattr(m, 'type', 'Unknown')}: {m.content}" for m in history_msgs])

    semantic_memory = state.get("semantic_memory", [])
    semantic_memory_str = ", ".join(semantic_memory) if semantic_memory else "none"

    tool_results = state.get("tool_results", [])
    retrieved_chunks = state.get("retrieved_chunks", [])

    # FIX: Use agent_action to detect if tool was called THIS turn only.
    # episode_log scans the ENTIRE session history and causes cross-turn contamination.
    # agent_action is set fresh by router_node for every single turn — no bleed-over possible.
    tool_was_called = state.get("agent_action", "") == "tool"

    if tool_was_called and tool_results:
        # Case 1: Tool was called AND returned results → use tool answer prompt
        context_str = ""
        for i, res in enumerate(tool_results, 1):
            context_str += f"[{i}] {res.get('title', '')}\n{res.get('content', '')}\nURL: {res.get('url', '')}\n\n"

        prompt = ANSWER_FROM_TOOL_PROMPT.format(
            question=question,
            tool_results=context_str
        )
        response = llm.invoke(prompt)
        answer = response.content.strip()

    elif tool_was_called and not tool_results:
        # Case 2: Tool was called BUT returned no results → honest fallback, no LLM, no paper chunks
        answer = (
            "I tried searching the web for this but couldn't find results. "
            "Please try rephrasing your question or ask something from the "
            "cs.AI research corpus."
        )

    else:
        # Case 3: Tool was NOT called this turn → use retrieval prompt with paper chunks
        context_str = ""
        for i, chunk in enumerate(retrieved_chunks, 1):
            context_str += (
                f"[{i}] Title: '{chunk.get('title', '')}'"
                f"\n     Paper ID: {chunk.get('paper_id', 'N/A')}"
                f"\n     URL: {chunk.get('url', 'N/A')}"
                f"\n     Page: {chunk.get('page_number', 'N/A')}"
                f"\n     Content: {chunk.get('chunk_text', '')}"
                f"\n\n"
            )

        prompt = ANSWER_PROMPT.format(
            question=question,
            retrieved_context=context_str,
            conversation_history=conversation_history,
            semantic_memory=semantic_memory_str
        )
        response = llm.invoke(prompt)
        answer = response.content.strip()

    if "messages" not in state:
        state["messages"] = []
    state["messages"].append(AIMessage(content=answer))

    turn_idx = len(state["messages"])
    if "episode_log" not in state:
        state["episode_log"] = []

    confidence = state.get("confidence", "none")
    state["episode_log"].append({
        "turn": turn_idx,
        "action": "answer",
        "details": {
            "used_tool": tool_was_called,
            "tool_had_results": bool(tool_results),
            "confidence": confidence
        }
    })

    log_trace(query_id, {
        "node": "answer",
        "used_tool": tool_was_called,
        "tool_had_results": bool(tool_results),
        "confidence": confidence,
        "answer_length": len(answer)
    })
    return state



def memory_node(state: AgentState) -> AgentState:
    query_id = state.get("current_query_id", "")
    
    state["messages"] = trim_conversation_memory(state.get("messages", []), max_messages=10)
    state["semantic_memory"] = extract_semantic_memory(state.get("messages", []), state.get("semantic_memory", []))
    
    log_trace(query_id, {
        "node": "memory",
        "semantic_memory_size": len(state.get("semantic_memory", [])),
        "messages_in_context": len(state.get("messages", []))
    })
    return state
