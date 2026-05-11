import copy
import json
import os
import sys
import time
from datetime import datetime

from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

# LLM for scoring
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0, api_key=GROQ_API_KEY)


# ── Imports ────────────────────────────────────────────────────────────────────
from eval.questions import eval_questions
from agent.graph import run_agent
from agent.state import AgentState

def _init_test_dir():
    os.makedirs("eval", exist_ok=True)
    i = 1
    while os.path.exists(os.path.join("eval", f"test_{i}")):
        i += 1
    d = os.path.join("eval", f"test_{i}")
    os.makedirs(d, exist_ok=True)
    return d

TEST_DIR = _init_test_dir()


# ── State factory ──────────────────────────────────────────────────────────────
def get_fresh_state(retrieval_config: str = "hybrid_reranker") -> AgentState:
    return {
        "messages": [],
        "semantic_memory": [],
        "episode_log": [],
        "retrieved_chunks": [],
        "tool_results": [],
        "current_query_id": "",
        "clarify_count": 0,
        "confidence": "",
        "agent_action": "",
        "retrieval_config": retrieval_config,
    }


# ── Scoring ────────────────────────────────────────────────────────────────────
def score_response(question: dict, actual_response: str, actual_action: str) -> dict:
    expected_action = question["expected_action"]

    # Normalise tool_call → tool
    resolved_action = actual_action
    if actual_action == "tool_call" and expected_action == "tool":
        resolved_action = "tool"

    action_correct = resolved_action == expected_action

    # LLM-as-judge for answer quality
    prompt = (
        "You are an evaluator. Score this answer strictly.\n\n"
        f"Question: {question['question']}\n"
        f"Pass criteria: {question['pass_criteria']}\n"
        f"Actual answer: {actual_response}\n\n"
        "Does the answer meet the pass criteria?\n"
        'Return ONLY valid JSON, no markdown, no explanation:\n'
        '{"pass": true, "reason": "one sentence"}'
    )

    answer_correct = False
    reason = "No reason provided"
    try:
        resp = llm.invoke(prompt)
        content = resp.content.strip()
        # Strip markdown code fences if present
        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
            content = content.strip()
        parsed = json.loads(content)
        answer_correct = bool(parsed.get("pass", False))
        reason = parsed.get("reason", "No reason provided")
    except Exception as e:
        reason = f"Scoring error: {e}"

    score = (1 if action_correct else 0) + (1 if answer_correct else 0)

    return {
        "id": question["id"],
        "question": question["question"],
        "category": question["category"],
        "expected_action": expected_action,
        "actual_action": actual_action,
        "action_correct": action_correct,
        "answer_correct": answer_correct,
        "score": score,
        "answer_preview": actual_response[:200],
        "notes": reason,
    }


# ── Single config evaluation ───────────────────────────────────────────────────
def run_eval(config: str = "hybrid_reranker") -> dict:
    print(f"\n=== Running eval with config: {config} ===")

    results = []
    saved_states: dict = {}

    for q in eval_questions:
        # Memory-dependent questions reuse prior state
        if q["id"] == "Q4" and "Q1" in saved_states:
            state = copy.deepcopy(saved_states["Q1"])
            state["retrieval_config"] = config
        elif q["id"] == "Q5" and "Q2" in saved_states:
            state = copy.deepcopy(saved_states["Q2"])
            state["retrieval_config"] = config
        else:
            state = get_fresh_state(config)

        try:
            response_text, updated_state = run_agent(q["question"], state)

            # Save states for dependent questions
            if q["id"] == "Q1":
                saved_states["Q1"] = copy.deepcopy(updated_state)
            if q["id"] == "Q2":
                saved_states["Q2"] = copy.deepcopy(updated_state)

            actual_action = updated_state.get("agent_action", "")
            result = score_response(q, response_text, actual_action)

        except Exception as e:
            print(f"  [ERROR] {q['id']}: {e}")
            result = {
                "id": q["id"],
                "question": q["question"],
                "category": q["category"],
                "expected_action": q["expected_action"],
                "actual_action": "error",
                "action_correct": False,
                "answer_correct": False,
                "score": 0,
                "answer_preview": "",
                "notes": f"Execution error: {e}",
            }

        results.append(result)
        status = "[v]" if result["action_correct"] else "[x]"
        ans_status = "[v]" if result["answer_correct"] else "[x]"
        print(
            f"  {q['id']} [{q['category']}]: "
            f"action {status}  answer {ans_status}  "
            f"=> {result['score']}/2"
        )
        
        # Pause to avoid rate limits
        time.sleep(5)

    # ── Summary table ──────────────────────────────────────────────────────────
    print(f"\nID  | Category    | Expected  | Actual    | Act  | Ans  | Score")
    print("-" * 70)
    for r in results:
        act = "[v]" if r["action_correct"] else "[x]"
        ans = "[v]" if r["answer_correct"] else "[x]"
        print(
            f"{r['id']:<3} | {r['category']:<11} | {r['expected_action']:<9} | "
            f"{r['actual_action']:<9} | {act:^4} | {ans:^4} | {r['score']}/2"
        )

    total = sum(r["score"] for r in results)
    print(f"\nTotal: {total}/20")

    # ── Per-category breakdown ─────────────────────────────────────────────────
    categories = {
        "happy_path": [0, 0],
        "memory":     [0, 0],
        "tool":       [0, 0],
        "clarify":    [0, 0],
        "refuse":     [0, 0],
    }
    for r in results:
        cat = r["category"]
        if cat in categories:
            categories[cat][0] += r["score"]
            categories[cat][1] += 2

    print("By category:")
    for cat, (scored, possible) in categories.items():
        print(f"  {cat:<11}: {scored}/{possible}")

    # ── Save per-config results ────────────────────────────────────────────────
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = os.path.join(TEST_DIR, f"results_{config}_{timestamp}.json")
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Results saved to {filepath}")

    return {"config": config, "total": total, "max": 20, "results": results}


# ── Ablation study ─────────────────────────────────────────────────────────────
def run_ablation():
    configs = ["dense_only", "hybrid", "hybrid_reranker"]
    all_results = {}

    for config in configs:
        result = run_eval(config)
        all_results[config] = result
        # Extra pause between configs
        print("Cooling down between configs (15s)...")
        time.sleep(10)

    # ── Final comparison table ─────────────────────────────────────────────────
    print("\n=== ABLATION RESULTS ===")
    print(f"{'Config':<20} | {'Score':<6} | vs baseline")
    print("-" * 50)

    baseline = all_results["dense_only"]["total"]
    for config in configs:
        score = all_results[config]["total"]
        if config == "dense_only":
            note = "baseline"
        elif config == "hybrid_reranker":
            diff = score - baseline
            sign = "+" if diff >= 0 else ""
            note = f"{sign}{diff} (SELECTED)"
        else:
            diff = score - baseline
            sign = "+" if diff >= 0 else ""
            note = f"{sign}{diff}"
        print(f"{config:<20} | {score:<2}/20 | {note}")

    # ── Save ablation summary ──────────────────────────────────────────────────
    best_config = max(all_results, key=lambda c: all_results[c]["total"])
    improvement = all_results["hybrid_reranker"]["total"] - baseline

    ablation_data = {
        "timestamp": datetime.now().isoformat(),
        "configs": {
            c: {"total": all_results[c]["total"], "max": 20, "results": all_results[c]["results"]}
            for c in configs
        },
        "summary": {
            "dense_only":                 all_results["dense_only"]["total"],
            "hybrid":                     all_results["hybrid"]["total"],
            "hybrid_reranker":            all_results["hybrid_reranker"]["total"],
            "best_config":                best_config,
            "improvement_from_baseline":  improvement,
        },
    }

    ablation_path = os.path.join(TEST_DIR, "ablation_results.json")
    with open(ablation_path, "w", encoding="utf-8") as f:
        json.dump(ablation_data, f, indent=2, ensure_ascii=False)
    print(f"\nAblation results saved to {ablation_path}")


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--ablation":
        run_ablation()
    else:
        cfg = sys.argv[1] if len(sys.argv) > 1 else "hybrid_reranker"
        run_eval(cfg)
