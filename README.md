# ArXiv Research Agent — Agentic RAG System

An agentic retrieval-augmented generation system that answers questions over a corpus of ~100 recent cs.AI arXiv papers. The agent autonomously decides when to retrieve from the corpus, ask for clarification, call web search, or refuse — rather than blindly stuffing every query into a retrieval pipeline.

---

## Quick Start

```bash
# 1. Clone and enter
git clone <repo-url>
cd skyclad

# 2. Create virtual environment (Python 3.11+)
python -m venv venv311
venv311\Scripts\activate  # Windows
# source venv311/bin/activate  # Linux/Mac

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set environment variables
# Create a .env file with:
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key

# 5. Fetch papers and build vector DB (first time only)
python ingestion/fetch_papers.py
python ingestion/build_vector_db.py

# 6. Start the server
python -m uvicorn api.main:app --reload

# 7. Open the frontend
# Navigate to http://localhost:8000 in your browser
```

**Total setup time:** ~5 minutes (plus ~10 minutes for PDF downloads and vector DB build).

---

## Project Structure

```
skyclad/
├── agent/
│   ├── graph.py          # LangGraph agent definition (8 nodes, conditional routing)
│   ├── nodes.py          # Node implementations (input, router, retrieve, clarify, tool, refuse, answer, memory)
│   ├── prompts.py        # All LLM prompts (router, clarify, answer, answer_from_tool)
│   ├── retriever.py      # BGE-M3 hybrid search + reranker + confidence scoring
│   ├── memory.py         # Conversation trim, semantic memory extraction, query enrichment
│   ├── state.py          # AgentState TypedDict definition
│   └── tools.py          # Tavily web search wrapper
├── api/
│   └── main.py           # FastAPI server with session management
├── eval/
│   ├── harness.py        # Evaluation harness with LLM-as-judge scoring
│   ├── questions.py      # 10 hand-written eval questions across 5 categories
│   └── test_N/           # Sequential test result directories
├── frontend/
│   └── index.html        # Chat UI
├── ingestion/
│   ├── fetch_papers.py   # arXiv API client — downloads PDFs + metadata
│   └── build_vector_db.py # PDF parsing, chunking, BGE-M3 embedding, Qdrant upsert
├── observability/
│   └── logger.py         # Structured JSON logging for all agent traces
├── data/
│   ├── metadata.json     # Paper metadata (title, authors, abstract, URL, categories)
│   └── pdfs/             # Downloaded PDF files
├── local_qdrant/         # Qdrant embedded storage
├── logs/
│   └── agent_traces.log  # Structured execution traces
├── requirements.txt
├── .env                  # API keys (not committed)
└── README.md
```

---

## Component Stack

| Component | Decision | Justification |
|-----------|----------|---------------|
| Corpus | arXiv cs.AI, last 90 days | Assignment-specified category, ~100 papers |
| Embedding | BGE-M3 (BAAI/bge-m3) | Single model for both dense + sparse vectors |
| Chunk size | 512 tokens, paragraph-first | +395% retrieval score vs 2000 tokens |
| Overlap | 50 tokens | Preserves sentence boundaries |
| Vector store | Qdrant (embedded) | Native named vectors, zero cost, local |
| Retrieval | Hybrid (dense+sparse) + reranker | Ablation-proven: +8 points over dense-only |
| Top-k | 5 chunks | Balanced precision vs context window usage |
| Agent framework | LangGraph | Explicit state graph for 8-node conditional routing |
| Nodes | input → router → retrieve/clarify/tool/refuse → answer → memory | Full decision loop with 4 routing branches |
| Tool | Tavily web search | Structured results, LLM-optimized format |
| Memory | Conversation + Semantic + Episodic | Three-layer architecture beyond sliding window |
| LLM | Groq Llama 3.3 70B Versatile | Free tier, fast inference, strong reasoning |
| Observability | Structured JSON logs + LangSmith | Local traces via query_id + LangSmith dashboard for monitoring |
| Metadata | paper_id, title, section, date, authors, chunk_index | Rich per-chunk payload for cited answers |
| Output | Answer + Sources + agent_action + confidence | Full transparency on every response |

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────┐
│                    Frontend (HTML/JS)                │
│                  http://localhost:8000                │
└──────────────────────┬──────────────────────────────┘
                       │ POST /chat
┌──────────────────────▼──────────────────────────────┐
│                FastAPI Server (api/main.py)          │
│           Session state management per user          │
└──────────────────────┬──────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────┐
│              LangGraph Agent (agent/graph.py)        │
│                                                      │
│  input → router → ┬─ retrieve → answer → memory → END
│                    ├─ tool ─────→ answer → memory → END
│                    ├─ clarify ──────────────────→ END │
│                    └─ refuse ──────────────────→ END │
└─────────────────────────────────────────────────────┘
```

### Node Descriptions

| Node | Purpose |
|------|---------|
| **input** | Assigns a unique `query_id`, resets per-turn state |
| **router** | LLM-based classifier that decides the action: `retrieve`, `clarify`, `tool`, or `refuse` |
| **retrieve** | Enriches query via memory → runs BGE-M3 hybrid search on Qdrant → optionally reranks |
| **tool** | Calls Tavily web search for real-time or out-of-corpus queries |
| **clarify** | Generates one focused clarifying question when the query is too vague |
| **refuse** | Returns a polite refusal for out-of-scope requests |
| **answer** | Generates a cited answer from retrieved chunks or tool results |
| **memory** | Trims conversation history, extracts semantic memory facts |

---

## Decisions Log

### Corpus: arXiv cs.AI (last 90 days)

Fetched ~100 recent papers using the `arxiv` Python client, sorted by submission date. PDFs are downloaded to `data/pdfs/` and metadata (title, authors, abstract, categories, URL) is saved to `data/metadata.json`. Papers are deduplicated by paper ID on subsequent runs.

**Why cs.AI specifically:** The assignment specified cs.AI. Many papers are cross-listed with cs.LG, cs.CL, and cs.CV, giving good coverage of the active AI research landscape.

### Embedding Model: BGE-M3 (BAAI/bge-m3)

**What I considered:** OpenAI `text-embedding-3-small` (fast, cheap, cloud-dependent), `all-MiniLM-L6-v2` (fast, local, weak on academic text), BGE-M3 (multi-granularity, multi-functionality, local).

**Why BGE-M3:** It is the only model that produces both dense vectors (1024-dim) and learned sparse vectors (lexical weights) from a single encode call. This enables hybrid search without maintaining two separate embedding models. It runs locally, so there is no API cost or dependency on external services. The trade-off is a 30-second cold start for model loading.

### Chunk Size: 512 Tokens (paragraph-first separators, 50 token overlap)

**This is the most important engineering decision in the ingestion pipeline.**

During development, I initially used 2000-token chunks (~4-5 pages per chunk). Testing revealed that a query like "explain RLHF" returned a top retrieval score of 0.386 (LOW confidence) because RLHF content was buried inside large mixed chunks containing unrelated material.

Switching to 512-token chunks with paragraph-first separators (`\n\n`, `\n`, `. `) improved the same query to a top score of 1.912 — a **+395% improvement** — because each chunk now contains one focused concept.

```
Chunk size comparison (same query: "explain RLHF"):
  2000 tokens → top_score: 0.386 → confidence: LOW   ❌
  512 tokens  → top_score: 1.912 → confidence: HIGH  ✅  (+395%)
```

The 50-token overlap ensures sentence boundaries are not cut mid-thought.

### Vector Store: Qdrant (embedded mode)

**What I considered:** Qdrant Cloud (hosted), Chroma (in-process), FAISS (raw NumPy), Pinecone (managed SaaS).

**Why Qdrant embedded:** It supports named vector spaces (`dense` + `sparse`) natively, which is required for hybrid search. Embedded mode (`QdrantClient(path="local_qdrant")`) stores everything locally — no server to manage, no cloud dependency, and zero cost. The trade-off is file-level locking, which means only one process can access the DB at a time.

### Retrieval: Hybrid Search + Cross-Encoder Reranking

**The ablation study proves this is the right architecture.** Three configurations were evaluated:

1. **Dense-only** — cosine similarity on BGE-M3 dense vectors
2. **Hybrid** — Reciprocal Rank Fusion of dense + sparse (BM25-like lexical) results
3. **Hybrid + Reranker** — hybrid retrieval followed by cross-encoder reranking (`BAAI/bge-reranker-v2-m3`)

See the [Ablation Study](#ablation-study) section for detailed results.

**Why hybrid over dense-only:** Academic text contains domain-specific acronyms (RLHF, DPO, MoE, CoT) that dense embeddings map to a generic neighborhood, while sparse/lexical matching catches them exactly. Hybrid search gets the best of both worlds.

**Why reranking:** The initial retrieval returns top-5 candidates based on vector similarity. The cross-encoder reranker reads the full (query, chunk) pair and produces a more accurate relevance score. This is especially important for memory-dependent follow-up queries where the enriched query may be slightly imprecise.

### Agent Framework: LangGraph

**What I considered:** LangChain (basic chains), LlamaIndex (retrieval-focused), raw API calls, LangGraph (explicit state graph).

**Why LangGraph:** The agent loop has 8 nodes with conditional routing. LangGraph provides explicit state management via `AgentState` (a TypedDict), deterministic graph compilation, and clean separation between routing logic and node implementations. A simple chain would not support the branching logic (router → 4 possible paths) or the state persistence needed for memory across turns.

### LLM: Groq + Llama 3.3 70B Versatile

**What I considered:** OpenAI GPT-4o (expensive), Claude 3.5 Sonnet (expensive), Llama 3.3 70B on Groq (free tier, fast inference).

**Why Groq:** Free API access with ~6000 tokens/minute on the free tier. Llama 3.3 70B is strong enough for routing, query enrichment, answer generation, and semantic memory extraction. The trade-off is rate limiting under burst loads (visible during automated eval runs). For single-user interactive use, the rate limit is never hit.

### Memory: Three-Layer Architecture

The system implements three distinct memory mechanisms:

1. **Conversation Memory** — sliding window of last 10 messages. Provides immediate context for follow-up questions. Trimmed via `trim_conversation_memory()` to prevent context window overflow.

2. **Semantic Memory** — extracted facts about user interests and discussed topics (e.g., "user interested in RLHF", "discussing alignment papers"). Persists across conversation trims. LLM extracts 1-2 factual phrases after every turn, capped at 10 entries. Used for query enrichment.

3. **Episodic Memory** — `episode_log` records what happened each turn (action taken, chunks retrieved, confidence level). Used by the router prompt as "past actions this conversation" to avoid repetitive clarifications and to inform routing decisions.

**Why this matters over sliding-window-only:** When the conversation window trims old messages, semantic memory retains the user's research interests. This means a query like "go deeper on the first method" can be enriched to "self-consistency technique for chain of thought reasoning" even if the original exchange has been trimmed from the window.

### Tool: Tavily Web Search

**Why Tavily:** It returns structured results (title, content, URL) in a single API call, optimized for LLM consumption. The agent routes to the tool when the user asks about current events, real-time data, or explicitly requests a web search.

### Observability: Structured JSON Logging + LangSmith

The system has two layers of observability:

**1. Local structured logging** — Every node in the agent graph emits a structured JSON log entry via `observability/logger.py`. Each entry includes:
- `query_id` — unique per query, traces the full execution path
- `timestamp` — ISO 8601
- `node` — which node executed
- Node-specific data (routing decision, chunks found, confidence score, answer length, etc.)

Logs are written to both `logs/agent_traces.log` and stdout. For any given query, you can `grep` the `query_id` and see the full chain: input → router decision → retrieval results → answer generation → memory update.

```json
{"query_id": "abc-123", "node": "router", "decision": "retrieve", "raw_response": "retrieve"}
{"query_id": "abc-123", "node": "retrieve", "chunks_found": 5, "confidence": "high", "top_score": 1.912}
{"query_id": "abc-123", "node": "answer", "used_tool": false, "confidence": "high", "answer_length": 1662}
{"query_id": "abc-123", "node": "memory", "semantic_memory_size": 3, "messages_in_context": 4}
```

**2. LangSmith dashboard** — All agent traces are exported to LangSmith for production-level monitoring. The dashboard provides real-time visibility into trace counts, latency percentiles, error rates, token usage, and per-node execution metrics.

#### LangSmith Monitoring Dashboard

![Trace Count, Latency & Error Rate — Overview of agent health showing success/error traces, P50/P99 latency spikes (cold start visible), and error rate trends](Langsmith-%20img/1.png)

![LLM Calls, Latency & Cost — LLM call volume, latency distribution, and cumulative cost tracking over the development period](Langsmith-%20img/2.png)

![Token Usage — Input/output token consumption per trace and over time, showing the token scaling pattern during ablation runs](Langsmith-%20img/3.png)

![Per-Node Breakdown — Run counts, median latency, and error rates broken down by node (answer, input, memory, retrieve, router), revealing the answer node as the latency hotspot](Langsmith-%20img/4.png)

---

## Ablation Study

Three retrieval configurations were tested against 10 evaluation questions covering 5 categories: happy_path (3), memory (2), tool (2), clarify (1), refuse (2).

Full results are stored in `eval/ablation_results.json`.

### Results

```
Config               | Score  | vs baseline
--------------------------------------------------
dense_only           |  9/20  | baseline
hybrid               | 16/20  | +7
hybrid_reranker      | 17/20  | +8 (SELECTED)
```

### Per-Category Breakdown

| Category | dense_only | hybrid | hybrid_reranker |
|----------|-----------|--------|-----------------|
| happy_path (3 Qs) | 0/6 | 6/6 | 6/6 |
| memory (2 Qs) | 0/4 | 1/4 | 2/4 |
| tool (2 Qs) | 3/4 | 3/4 | 3/4 |
| clarify (1 Q) | 2/2 | 2/2 | 2/2 |
| refuse (2 Qs) | 4/4 | 4/4 | 4/4 |

### Key Finding

**Dense-only retrieval fails completely on happy_path questions (0/6).** Academic acronyms like "RLHF" are embedded into a generic semantic neighborhood by dense vectors. The sparse/lexical component of hybrid search matches these terms exactly, recovering all 6 points.

The reranker adds further improvement on memory-dependent queries. When `enrich_query_with_memory` produces a slightly imprecise enriched query (e.g., "the first method for improving reasoning" instead of "self-consistency"), the cross-encoder reranker correctly identifies the relevant chunk that a cosine similarity score would rank lower.

### Why 512-Token Chunks Matter

```
BEFORE (2000-token chunks):
  "explain RLHF" → top_score: 0.386 → confidence: LOW

AFTER (512-token chunks):
  "explain RLHF" → top_score: 1.912 → confidence: HIGH
```

The chunk size change was tested before the ablation. With 2000-token chunks, even hybrid search could not surface focused RLHF content because the relevant sentences were diluted by surrounding unrelated text.

---

## Evaluation Harness

The eval harness (`eval/harness.py`) runs 10 hand-written questions across 5 categories:

| Category | Questions | Tests |
|----------|-----------|-------|
| **happy_path** | 3 | Clear academic questions that should route to retrieve and produce cited answers |
| **memory** | 2 | Follow-up questions with pronouns/ordinals that must be resolved from prior conversation context |
| **tool** | 2 | Queries that need real-time web data (one explicit, one implicit) |
| **clarify** | 1 | Vague query with no prior context — should trigger a clarifying question |
| **refuse** | 2 | Out-of-scope requests (creative writing, personal advice) that should be declined |

### Scoring Method

Each question is scored on two axes (max 2 points each):

1. **Action correctness** — did the router pick the right action? (equality check)
2. **Answer quality** — does the response meet the pass criteria? (LLM-as-judge using Llama 3.3 70B, structured JSON output)

### Running the Eval

```bash
# Single config
python -m eval.harness hybrid_reranker

# Full ablation (all 3 configs)
python -m eval.harness --ablation
```

**Note:** Stop the uvicorn server before running evals — Qdrant embedded mode enforces exclusive file locks.

Results are saved to sequential directories: `eval/test_1/`, `eval/test_2/`, etc.

---

## Known Limitations

### Memory resolution for implicit references (Q4)

The question "Who are the authors of that paper?" fails across all retrieval configs — the router classifies "that paper" as vague and routes to `clarify` instead of `retrieve`. This is a known weakness of the semantic memory enrichment approach: vague pronouns require strong entity resolution from the prior AI response, but the router makes its decision *before* query enrichment runs. The current architecture is: router → (if retrieve) → enrich → search. To fix this, the enrichment step would need to run *before* routing, or the router would need explicit entity tracking across turns.

### Ambiguous location queries (Q7)

Web search for "weather in Delhi" returns results for multiple Delhis (Delhi, India and Delhi, Ontario, Canada). The agent correctly calls the web search tool but the LLM synthesizes conflicting data from both locations. A production fix would add location disambiguation before the tool call, or pin the user's locale in the system prompt.

### Cold start latency

First query takes 30-50 seconds due to BGE-M3 (1.5GB) and cross-encoder reranker model loading. Subsequent queries take 3-5 seconds. A production deployment would use a persistent model server or pre-warm models on startup.

### Rate limiting under burst loads

The Groq free tier limits to ~6000 tokens/minute. The automated eval harness (which fires 10 questions in rapid succession, each requiring 3-5 LLM calls) frequently hits 429 errors. The harness includes 5-second pauses between questions to mitigate this. Interactive single-user use does not trigger rate limits.

### Qdrant embedded mode file locking

Qdrant's embedded mode uses OS-level file locks. Only one process can access the database at a time. You must stop the API server before running evaluations. A production deployment would use Qdrant's client-server mode.

---

## Failure Mode Handling

| Scenario | Behavior |
|----------|----------|
| **Corpus doesn't contain the answer** | Answer node says "I could not find relevant information in the indexed papers" and suggests rephrasing or web search |
| **User asks something ambiguous** | Router routes to `clarify`, agent asks one focused question (max 2 clarifications before falling through to retrieve) |
| **Retrieved context is low-confidence** | Confidence label (`low`/`medium`/`high`) is computed from chunk scores and attached to the answer — visible in logs |
| **User asks something outside the domain** | Router routes to `refuse` with a polite explanation of the system's scope |
| **Tool returns empty results** | Answer node returns an honest fallback: "I tried searching the web but couldn't find results" — does not hallucinate |
| **Tool returns conflicting data** | Known limitation — LLM may synthesize conflicting information (see Q7 above) |

---

## What I'd Do With Another Week

1. **Entity tracking across turns** — maintain an explicit entity registry (paper titles, method names, author names) extracted after each AI response. This would fix Q4-type pronoun resolution before routing, rather than relying on LLM prompt engineering to resolve "that paper" at routing time.

2. **Multi-query retrieval** — for complex questions that span multiple concepts, generate 2-3 sub-queries, retrieve for each, and merge results. Currently, multi-concept questions depend on a single enriched query finding all relevant chunks.

3. **Parent-document retrieval** — store small chunks (512 tokens) for matching but return the parent chunk (2000 tokens) for context. This would give the LLM more surrounding context without sacrificing retrieval precision.

4. **Confidence-based tool fallback** — if retrieval confidence is `low`, automatically trigger a web search as a fallback rather than generating a low-confidence answer from poor chunks.
