# Skyclad arXiv Research Agent

## Setup (under 10 minutes)

1. **Clone the repository:**
   ```bash
   git clone <repository_url>
   cd skyclad-arxiv-agent
   ```

2. **Install dependencies:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Configure Environment Variables:**
   Create a `.env` file in the root directory with your keys:
   ```env
   GROQ_API_KEY=your_groq_api_key
   TAVILY_API_KEY=your_tavily_api_key
   ```

4. **Run Data Ingestion:**
   ```bash
   # Fetch papers via arXiv API
   python -m ingestion.fetch_papers
   # Build the Qdrant vector database
   python -m ingestion.build_vector_db
   ```

5. **Run the FastAPI Server:**
   ```bash
   uvicorn api.main:app --reload
   # Navigate to http://localhost:8000/ to access the frontend UI
   ```

## Architecture Overview

```text
                      +-------------------+
                      |   User / Browser  |
                      | (frontend / UI)   |
                      +---------+---------+
                                |
                         [ POST /chat ]
                                |
                      +---------v---------+
                      |   FastAPI Server  |
                      |  (Session Mgmt)   |
                      +---------+---------+
                                |
                      +---------v---------+
                      |  LangGraph Agent  |
                      |  (State Machine)  |
                      +----+---------+----+
                           |         |
          +----------------v-+     +-v----------------+
          | LLM (Groq Llama) |     |  Memory Nodes    |
          | Router & Answer  |     | (Trim, Extract)  |
          +------------------+     +------------------+
                           |
          +----------------v------------------+
          |         Retrieval Engine          |
          |  (BGE-M3 + Qdrant + Reranker)     |
          |  OR Tavily Web Search Tool        |
          +-----------------------------------+
```

## Decisions Log

**1. Corpus choice — arXiv cs.AI papers**
I chose the arXiv cs.AI category to provide a dense, highly specialized, and technically rigorous domain for the agent to navigate. Bounding the corpus to recent AI papers enables a clear evaluation of the agent's ability to digest dense technical context over shallow general knowledge. The tradeoff is that the system's baseline academic knowledge is strictly limited to this silo, requiring external tools for general inquiries.

**2. Embedding model — BGE-M3**
I selected BAAI's BGE-M3 over standard OpenAI embeddings because it natively generates multi-vector representations (dense, sparse/lexical, and colbert) in a single pass. This unlocks powerful out-of-the-box hybrid search capabilities required for complex academic texts without needing multiple separate embedding pipelines. The accepted tradeoff is the need for slightly heavier local compute or hosted model infrastructure compared to simple REST API calls.

**3. Chunk size — 512 tokens with paragraph-first splitting**
I configured a chunk size of 512 tokens combined with paragraph-centric text splitting. Academic papers rely on distinct, cohesive paragraphs to convey specific concepts; 512 tokens ensures a full conceptual unit is captured without diluting the semantic meaning like a massive 1024-token chunk might, nor fracturing sentences like a 400-token limit would. The tradeoff is a modestly larger index size and more granular retrieval payloads.

**4. Vector store — Qdrant**
Qdrant was chosen over alternatives like ChromaDB or Pinecone because it offers robust, native support for advanced sparse-dense hybrid retrieval (using `Prefetch` and `FusionQuery`) right at the database layer. This allows the system to seamlessly leverage the dual outputs of BGE-M3 with minimal latency. The tradeoff is a steeper initial learning curve and configuration complexity compared to the plug-and-play nature of simpler vector stores.

**5. Retrieval technique — Hybrid search**
I implemented hybrid search (combining dense semantic vectors and sparse lexical weights) because academic queries often require both broad conceptual matching ("reasoning in LLMs") and exact keyword matching (specific algorithm names or acronyms like "RLHF"). This approach maximizes recall across the dense cs.AI corpus. The tradeoff is increased index storage and slightly higher query latency due to computing multiple distance metrics.

**6. Reranking — bge-reranker-v2-m3**
The BGE cross-encoder reranker was introduced as a post-retrieval step to refine the wider net cast by the hybrid search. By retrieving 20 candidates and reranking down to the top 5, we achieve massive gains in context precision before passing data to the LLM. The accepted tradeoff is the added latency penalty of running a transformer model sequentially over multiple text pairs per query.

**7. Agent framework — LangGraph**
I utilized LangGraph instead of standard LangChain chains or LlamaIndex wrappers. LangGraph models the agent strictly as a cyclic state machine with explicitly defined nodes and conditional routing edges, which provides unmatched predictability, debuggability, and control over multi-turn interactions. The tradeoff is a significant increase in boilerplate code and state-management overhead.

**8. Memory design**
The memory architecture is split into 3 distinct tiers to optimize LLM context limits: a basic truncation tier limits raw chat history to the last 10 messages; an extraction tier condenses new facts (user preferences/constraints) into an ongoing list of semantic metadata; and an enrichment tier utilizes these facts to proactively rewrite queries before retrieval. This prevents context bloat at the cost of requiring two additional "background" LLM calls per turn.

**9. Tool choice — Tavily web search**
Tavily was integrated as a web search tool rather than relying strictly on an arXiv API fallback. Since the local Qdrant database already covers the deep arXiv knowledge, Tavily acts as an effective "escape hatch" for non-academic queries (news, weather, general info) without polluting the academic retrieval pipeline. The tradeoff is the reliance on a third-party commercial API for general knowledge routing.

**10. LLM — Groq llama-3.3-70b-versatile**
I opted for Groq's Llama 3.3 70B model due to its industry-leading inference speed and robust reasoning capabilities. Because our LangGraph architecture and memory tiers require multiple independent LLM calls per user turn (routing, semantic extraction, query enrichment, answering), inference latency is the primary bottleneck; Groq minimizes this delay beautifully. The tradeoff is dealing with stricter rate limits compared to paid OpenAI tiers.

## Ablation Results

*(Execute `python -m eval.harness --ablation` to populate this table locally)*

| Config              | Score  | Notes |
|---------------------|--------|-------|
| dense_only          | X/20   | baseline |
| hybrid              | X/20   | +N from dense_only |
| hybrid_reranker     | X/20   | +N from hybrid, SELECTED |

**LangSmith Experiment Link:** [Insert Link Here]

## Failure Modes Observed

1. **Hallucination on Empty Retrieval:** When the retriever fails to find relevant chunks, standard LLMs often hallucinate facts to please the user.
   *Handling:* The system utilizes an explicit `ANSWER_PROMPT` instructing the agent to actively refuse answering and state "I could not find relevant information" if the injected context is insufficient.
2. **Infinite Clarification Loops:** Agents instructed to ask clarifying questions can get stuck repeatedly asking the user for more details.
   *Handling:* We track a `clarify_count` integer in the LangGraph state. The `ROUTER_PROMPT` is strictly instructed to force a `retrieve` or `tool` action if the count exceeds 2.
3. **Pronoun Ambiguity in Search:** Users frequently ask "Who wrote *that* paper?" or "Tell me more about *it*", causing standard retrievers to fail violently on the vague query.
   *Handling:* Tier 3 of the memory architecture runs `enrich_query_with_memory` prior to retrieval, actively rewriting the query to resolve pronouns using the semantic memory payload.
4. **Out of Scope Inquiries:** Users asking math equations or asking for creative writing.
   *Handling:* The Router node contains explicit rules separating `tool` (web search) from `refuse`. Irrelevant requests are routed to the `refuse_node` which returns a hardcoded boundary message.

## Evaluation

The test suite evaluates 10 rigorously defined questions spanning five categories: `happy_path`, `memory`, `tool`, `clarify`, and `refuse`. 
The `eval/harness.py` engine utilizes a two-step LLM-as-a-judge scoring methodology:
1. **Action Score (1 pt):** Verifies the LangGraph router selected the correct node (e.g. `retrieve` vs `refuse`).
2. **Answer Score (1 pt):** Uses the Groq LLM to analyze the actual textual response against a strict, predefined `pass_criteria` (e.g., verifying specific citations were included).
The total possible score is 20 points.

## What I Would Do With Another Week

1. **Document-Level Metadata Filtering (Self-Querying):** I would upgrade the retrieval node to use a self-querying retriever. This would allow the LLM to extract year constraints (e.g., "papers from 2024") from the query and apply them as hard metadata filters in Qdrant, rather than relying purely on vector similarity to surface temporal relevance.
2. **Streaming Responses:** The current FastAPI setup waits for the entire LangGraph sequence to resolve before responding. I would implement Server-Sent Events (SSE) and leverage LangChain's async streaming callbacks to stream the final answer node tokens directly to the frontend, drastically improving perceived latency.
3. **Graph-based RAG / Multi-Hop Retrieval:** I would parse the citations and author relationships from the arXiv XML dumps to build a property graph (using Neo4j). This would allow the agent to traverse citation chains to answer "What papers cite the attention mechanism?" with perfect deterministic accuracy instead of relying on semantic proximity.
4. **Agentic Reflection Node:** I would introduce a "reflection" node post-retrieval. If the retrieved chunks have low similarity scores (or the confidence function returns "low"), the graph would route back to the query enrichment node to try alternative search phrasing before giving up and generating a negative answer.
5. **Persistent PostgreSQL Session Memory:** Currently, session state is held in an ephemeral Python dictionary. I would implement `langgraph.checkpoint.postgres` to persist threaded histories across server restarts, allowing users to resume long-running research sessions days later.

## Known Limitations

- **Rate Limits:** Because the memory and routing design heavily leverages the Groq API for rapid inference, the free-tier rate limits can easily be tripped during rapid multi-turn conversations or extensive evaluation runs.
- **Context Window Blindspots:** While the 512-token chunks are effective, complex mathematical proofs spanning multiple pages in an arXiv PDF are likely to be fractured and poorly represented by the retriever.
- **Dependency on PDF Parsing Quality:** PyPDFLoader struggles with two-column academic layouts and complex LaTeX tables, occasionally injecting noise into the text chunks that degrades the BGE-M3 embedding quality.
