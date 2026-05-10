import json
import os
import sys
from datetime import datetime

from eval.questions import eval_questions
from agent.graph import run_agent
from agent.state import AgentState
from langchain_groq import ChatGroq

from dotenv import load_dotenv

import agent.nodes
original_retrieve = agent.nodes.retrieve

load_dotenv()

# Initialize LLM for scoring
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0, api_key=GROQ_API_KEY)


def get_fresh_state() -> AgentState:
    return {
        "messages": [],
        "semantic_memory": [],
        "episode_log": [],
        "retrieved_chunks": [],
        "tool_results": [],
        "current_query_id": "",
        "clarify_count": 0,
        "confidence": "",
        "agent_action": ""
    }


def score_response(question: dict, actual_response: str, actual_action: str) -> dict:
    expected_action = question["expected_action"]
    action_correct = actual_action == expected_action
    
    prompt = f"""Given this pass criteria: {question['pass_criteria']}
And this actual answer: {actual_response}
Did the answer meet the criteria? 
Return JSON only: {{"pass": true, "reason": "one sentence"}}"""

    try:
        response = llm.invoke(prompt)
        content = response.content.strip()
        # Clean up Markdown JSON blocks if present
        if content.startswith("```json"):
            content = content[7:-3].strip()
        elif content.startswith("```"):
            content = content[3:-3].strip()
            
        result_json = json.loads(content)
        answer_correct = result_json.get("pass", False)
        reason = result_json.get("reason", "No reason provided")
    except Exception as e:
        print(f"Scoring error for {question['id']}: {e}")
        answer_correct = False
        reason = f"Scoring exception: {e}"

    score = 0
    if action_correct:
        score += 1
    if answer_correct:
        score += 1

    return {
        "id": question["id"],
        "question": question["question"],
        "category": question["category"],
        "expected_action": expected_action,
        "actual_action": actual_action,
        "action_correct": action_correct,
        "answer_correct": answer_correct,
        "score": score,
        "notes": reason
    }


def run_eval(config: str = "hybrid_reranker") -> int:
    print(f"\nStarting evaluation suite with config: {config}")
    
    # Monkey-patch retrieve to force the desired config
    def patched_retrieve(query, config="ignored"):
        return original_retrieve(query, config=config) # Use the outer 'config' variable! Wait, this has a bug if I use the same name.
    
    # Let's write the monkey patch cleanly
    def _forced_retrieve(query, **kwargs):
        return original_retrieve(query, config=config)
        
    agent.nodes.retrieve = _forced_retrieve
    
    results = []
    saved_states = {}
    
    for q in eval_questions:
        print(f"Running {q['id']}...")
        if q["id"] == "Q4":
            state = saved_states.get("Q1", get_fresh_state())
        elif q["id"] == "Q5":
            state = saved_states.get("Q2", get_fresh_state())
        else:
            state = get_fresh_state()
            
        try:
            response_text, updated_state = run_agent(q["question"], state)
            
            # Save states for dependent questions
            if q["id"] == "Q1":
                saved_states["Q1"] = updated_state
            if q["id"] == "Q2":
                saved_states["Q2"] = updated_state
                
            actual_action = updated_state.get("agent_action", "")
            
            # Treat "tool_call" action interchangeably with "tool" for scoring
            if actual_action == "tool_call" and q["expected_action"] == "tool":
                actual_action = "tool"
                
            score_data = score_response(q, response_text, actual_action)
            results.append(score_data)
            
        except Exception as e:
            print(f"Execution failed for {q['id']}: {e}")
            results.append({
                "id": q["id"],
                "question": q["question"],
                "category": q["category"],
                "expected_action": q["expected_action"],
                "actual_action": "error",
                "action_correct": False,
                "answer_correct": False,
                "score": 0,
                "notes": f"Execution error: {e}"
            })

    # Restore original retrieve
    agent.nodes.retrieve = original_retrieve

    # Print table
    print("\nID  | Category    | Expected  | Actual   | Action✓ | Answer✓ | Score")
    print("-" * 75)
    for r in results:
        action_mark = "✅" if r["action_correct"] else "❌"
        answer_mark = "✅" if r["answer_correct"] else "❌"
        print(f"{r['id']:<3} | {r['category']:<11} | {r['expected_action']:<9} | {r['actual_action']:<8} | {action_mark:^7} | {answer_mark:^7} | {r['score']}/2")
        
    # Print summary
    total_score = sum(r["score"] for r in results)
    print(f"\nTotal: {total_score}/20")
    
    categories = {"happy_path": [0, 0], "memory": [0, 0], "tool": [0, 0], "clarify": [0, 0], "refuse": [0, 0]}
    for r in results:
        cat = r["category"]
        categories[cat][0] += r["score"]
        categories[cat][1] += 2
        
    print("By category: " + ", ".join([f"{k}: {v[0]}/{v[1]}" for k, v in categories.items()]))
    
    # Save results
    os.makedirs("eval", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = f"eval/results_{config}_{timestamp}.json"
    with open(filepath, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {filepath}")
    
    return total_score


def run_ablation():
    print("Starting Ablation Study for Retrieval Configs")
    
    configs = ["dense_only", "hybrid", "hybrid_reranker"]
    scores = {}
    
    for config in configs:
        score = run_eval(config)
        scores[config] = score
        
    print("\n=== FINAL ABLATION COMPARISON ===")
    print(f"{'Config':<20} | {'Score':<6} | Notes")
    print("-" * 50)
    
    dense_score = scores.get("dense_only", 0)
    hybrid_score = scores.get("hybrid", 0)
    hybrid_reranker_score = scores.get("hybrid_reranker", 0)
    
    print(f"{'dense_only':<20} | {dense_score:<2}/20 | baseline")
    
    diff_hybrid = hybrid_score - dense_score
    sign_h = "+" if diff_hybrid >= 0 else ""
    print(f"{'hybrid':<20} | {hybrid_score:<2}/20 | {sign_h}{diff_hybrid} from dense_only")
    
    diff_reranker = hybrid_reranker_score - hybrid_score
    sign_r = "+" if diff_reranker >= 0 else ""
    print(f"{'hybrid_reranker':<20} | {hybrid_reranker_score:<2}/20 | {sign_r}{diff_reranker} from hybrid, SELECTED")
    
    os.makedirs("eval", exist_ok=True)
    ablation_filepath = "eval/ablation_results.json"
    with open(ablation_filepath, "w") as f:
        json.dump(scores, f, indent=2)
    print(f"\nAblation results saved to {ablation_filepath}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--ablation":
        run_ablation()
    else:
        run_eval()
