from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage

from agent.state import AgentState
from agent.nodes import (
    input_node, 
    router_node, 
    retrieve_node, 
    clarify_node, 
    tool_node, 
    refuse_node, 
    answer_node, 
    memory_node
)

def routing_function(state: AgentState) -> str:
    """
    Reads the agent_action from the state and routes to the appropriate node.
    """
    return state.get("agent_action", "retrieve")

# 1. Create graph
graph = StateGraph(AgentState)

# 2. Add all nodes
graph.add_node("input", input_node)
graph.add_node("router", router_node)
graph.add_node("retrieve", retrieve_node)
graph.add_node("clarify", clarify_node)
graph.add_node("tool", tool_node)
graph.add_node("refuse", refuse_node)
graph.add_node("answer", answer_node)
graph.add_node("memory", memory_node)

# 3. Add edges
graph.set_entry_point("input")
graph.add_edge("input", "router")

graph.add_conditional_edges(
    "router",
    routing_function,
    {
        "retrieve": "retrieve",
        "clarify": "clarify",
        "tool": "tool",
        "refuse": "refuse"
    }
)

graph.add_edge("retrieve", "answer")
graph.add_edge("tool", "answer")
graph.add_edge("answer", "memory")
graph.add_edge("memory", END)
graph.add_edge("clarify", END)
graph.add_edge("refuse", END)

# 4. Compile
app = graph.compile()

# 5. Export a function
def run_agent(user_input: str, state: AgentState) -> tuple[str, AgentState]:
    """
    Runs the agent given a user input and the current state.
    Returns a tuple of (last_ai_message_content, new_state).
    """
    if "messages" not in state:
        state["messages"] = []
        
    state["messages"].append(HumanMessage(content=user_input))
    
    result = app.invoke(state)
    
    # Extract last AI message from result["messages"]
    if result.get("messages"):
        last_message = result["messages"][-1]
        last_ai_message_content = last_message.content if hasattr(last_message, 'content') else str(last_message)
    else:
        last_ai_message_content = "Error: No messages returned."
        
    return last_ai_message_content, result
