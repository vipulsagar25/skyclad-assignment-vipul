from typing import TypedDict
from langchain_core.messages import BaseMessage

class AgentState(TypedDict):
    """
    State definition for the LangGraph agent.
    """
    messages: list[BaseMessage]
    semantic_memory: list[str]
    episode_log: list[dict]
    retrieved_chunks: list[dict]
    tool_results: list[dict]
    current_query_id: str
    clarify_count: int
    confidence: str
    agent_action: str
    retrieval_config: str  # "dense_only" | "hybrid" | "hybrid_reranker"
