import os
from typing import List, Dict, Any
from uuid import uuid4
from dotenv import load_dotenv

# ── LangSmith must be configured BEFORE any langchain imports ─────────────────
load_dotenv()
os.environ["LANGCHAIN_TRACING_V2"] = os.getenv("LANGCHAIN_TRACING_V2", "false")
os.environ["LANGCHAIN_API_KEY"]     = os.getenv("LANGCHAIN_API_KEY", "")
os.environ["LANGCHAIN_PROJECT"]     = os.getenv("LANGCHAIN_PROJECT", "skyclad-arxiv-agent")
# ─────────────────────────────────────────────────────────────────────────────

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from langchain_core.messages import HumanMessage
from agent.graph import run_agent
from agent.state import AgentState

# APP SETUP
app = FastAPI(title="Skyclad arXiv Agent")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# SESSION STORAGE
sessions: dict = {}

def get_or_create_session(session_id: str) -> AgentState:
    if session_id in sessions:
        return sessions[session_id]
    
    new_state: AgentState = {
        "messages": [],
        "semantic_memory": [],
        "episode_log": [],
        "retrieved_chunks": [],
        "tool_results": [],
        "current_query_id": "",
        "clarify_count": 0,
        "confidence": "",
        "agent_action": "",
        "retrieval_config": "hybrid_reranker"
    }
    sessions[session_id] = new_state
    return new_state

# PYDANTIC MODELS
class ChatRequest(BaseModel):
    message: str
    session_id: str = ""

class ChatResponse(BaseModel):
    response: str
    session_id: str
    agent_action: str
    confidence: str
    sources: List[dict]
    web_search_used: bool
    debug: dict

# ENDPOINTS
@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    session_id = request.session_id
    if not session_id:
        session_id = str(uuid4())
        
    state = get_or_create_session(session_id)
    
    try:
        response_text, updated_state = run_agent(request.message, state)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
        
    sessions[session_id] = updated_state
    
    chunks = updated_state.get("retrieved_chunks", [])
    extracted_sources = [
        {"title": c.get("title", ""), "url": c.get("url", ""), "score": c.get("score", 0)} 
        for c in chunks[:3]
    ]
    
    episode_log = updated_state.get("episode_log", [])
    
    debug_info = {
        "last_action": episode_log[-1] if episode_log else {},
        "semantic_memory": updated_state.get("semantic_memory", [])
    }
    
    return ChatResponse(
        response=response_text,
        session_id=session_id,
        agent_action=updated_state.get("agent_action", ""),
        confidence=updated_state.get("confidence", ""),
        sources=extracted_sources,
        web_search_used=len(updated_state.get("tool_results", [])) > 0,
        debug=debug_info
    )

@app.get("/health")
async def health_check():
    return {"status": "ok"}

@app.get("/")
async def serve_index():
    if not os.path.exists("frontend/index.html"):
        raise HTTPException(status_code=404, detail="Index file not found")
    return FileResponse("frontend/index.html")

@app.delete("/session/{session_id}")
async def delete_session(session_id: str):
    if session_id in sessions:
        del sessions[session_id]
        return {"deleted": session_id}
    return {"deleted": None, "message": "Session not found"}
