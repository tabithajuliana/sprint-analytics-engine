"""
model_comparison.py
--------------------
Compares four approaches for root cause classification and recommendation
generation on the same sprint delay scenarios:

  1. Claude (Anthropic API)          - LLM reasoning
  2. Mistral (Mistral API)           - LLM reasoning (Signals AI stack)
  3. Random Forest                   - current approach (baseline)
  4. Zero-shot classifier            - sentence transformer, no API needed

Run:
  python3 model_comparison.py              # runs all 4 models
  python3 model_comparison.py --model rf   # run only random forest
  python3 model_comparison.py --model llm  # run only LLM models
"""

import json
import pickle
import argparse
import numpy as np
from datetime import datetime


# ── TEST SCENARIOS ────────────────────────────────────────────────────────────
# Same scenarios across all models so outputs are directly comparable.
# Each scenario mirrors real sprint situations Gokul described.

SCENARIOS = [
    {
        "id": "S1",
        "name": "Gokul's example — assignee on other tickets",
        "raw_context": {
            "issue_id":          "PROJ-123",
            "issue_type":        "bug",
            "story_points":      3,
            "assignee":          "gokul",
            "sprint_id":         "sprint_05",
            "delayed_state":     "qa",
            "actual_duration_days": 6,
            "expected_days":     2.0,
            "sprint_start":      "2024-02-01",
            "issue_entered_state": "2024-02-05",
            "assignee_other_tickets_during_delay": [
                {"ticket": "PROJ-118", "state": "in_progress", "story_points": 5},
                {"ticket": "PROJ-119", "state": "in_progress", "story_points": 3},
                {"ticket": "PROJ-120", "state": "code_review", "story_points": 2},
                {"ticket": "PROJ-121", "state": "in_progress", "story_points": 8},
                {"ticket": "PROJ-122", "state": "in_progress", "story_points": 3},
            ],
            "scope_creep_tickets_in_sprint": 0,
            "prev_stage_delay_days": 0.5,
            "comments": [],
        },
        "rf_features": {
            "scope_creep_flag": 0, "assignee_concurrent": 5,
            "assignee_overloaded_flag": 1, "prev_stage_delay_days": 0.5,
            "late_handoff_flag": 0, "dependency_flag": 0, "hygiene_flag": 0,
            "delay_severity": 2.0, "story_points_large": 0, "is_bug": 1,
            "stage_is_qa_or_review": 1, "assignee_concurrent_norm": 1.0,
        },
        "expected_root_cause": "assignee_overloaded",
    },
    {
        "id": "S2",
        "name": "Scope creep derailing existing plan",
        "raw_context": {
            "issue_id":          "PROJ-145",
            "issue_type":        "story",
            "story_points":      8,
            "assignee":          "alice",
            "sprint_id":         "sprint_06",
            "delayed_state":     "in_progress",
            "actual_duration_days": 9,
            "expected_days":     3.0,
            "sprint_start":      "2024-02-15",
            "issue_entered_state": "2024-02-15",
            "assignee_other_tickets_during_delay": [
                {"ticket": "PROJ-140", "state": "in_progress", "story_points": 3},
                {"ticket": "PROJ-141", "state": "in_progress", "story_points": 5},
            ],
            "scope_creep_tickets_in_sprint": 3,
            "scope_creep_story_points": 13,
            "sprint_original_capacity": 20,
            "sprint_current_load": 33,
            "prev_stage_delay_days": 0.2,
            "comments": [],
        },
        "rf_features": {
            "scope_creep_flag": 1, "assignee_concurrent": 2,
            "assignee_overloaded_flag": 0, "prev_stage_delay_days": 0.2,
            "late_handoff_flag": 0, "dependency_flag": 0, "hygiene_flag": 0,
            "delay_severity": 2.0, "story_points_large": 1, "is_bug": 0,
            "stage_is_qa_or_review": 0, "assignee_concurrent_norm": 0.4,
        },
        "expected_root_cause": "scope_creep",
    },
    {
        "id": "S3",
        "name": "Late handoff from code review",
        "raw_context": {
            "issue_id":          "PROJ-167",
            "issue_type":        "story",
            "story_points":      5,
            "assignee":          "bob",
            "sprint_id":         "sprint_07",
            "delayed_state":     "qa",
            "actual_duration_days": 4,
            "expected_days":     2.5,
            "sprint_start":      "2024-03-01",
            "issue_entered_state": "2024-03-08",
            "assignee_other_tickets_during_delay": [
                {"ticket": "PROJ-160", "state": "in_progress", "story_points": 2},
            ],
            "prev_stage":        "code_review",
            "prev_stage_duration_days": 7,
            "prev_stage_expected_days": 2.0,
            "prev_stage_delay_days": 5.0,
            "scope_creep_tickets_in_sprint": 0,
            "comments": [],
        },
        "rf_features": {
            "scope_creep_flag": 0, "assignee_concurrent": 1,
            "assignee_overloaded_flag": 0, "prev_stage_delay_days": 5.0,
            "late_handoff_flag": 1, "dependency_flag": 0, "hygiene_flag": 0,
            "delay_severity": 0.6, "story_points_large": 0, "is_bug": 0,
            "stage_is_qa_or_review": 1, "assignee_concurrent_norm": 0.2,
        },
        "expected_root_cause": "late_handoff",
    },
    {
        "id": "S4",
        "name": "Burnout — engineer overloaded across 5 sprints",
        "raw_context": {
            "issue_id":          "PROJ-189",
            "issue_type":        "bug",
            "story_points":      3,
            "assignee":          "carol",
            "sprint_id":         "sprint_09",
            "delayed_state":     "in_progress",
            "actual_duration_days": 8,
            "expected_days":     2.0,
            "sprint_start":      "2024-03-29",
            "issue_entered_state": "2024-03-29",
            "assignee_other_tickets_during_delay": [
                {"ticket": f"PROJ-{180+i}", "state": "in_progress", "story_points": 3}
                for i in range(7)
            ],
            "assignee_sprint_history": {
                "sprints_flagged": 5,
                "total_sprints":   9,
                "avg_concurrent_tickets": 6.8,
                "avg_delay_days": 4.2,
            },
            "scope_creep_tickets_in_sprint": 1,
            "prev_stage_delay_days": 0.3,
            "comments": [],
        },
        "rf_features": {
            "scope_creep_flag": 0, "assignee_concurrent": 7,
            "assignee_overloaded_flag": 1, "prev_stage_delay_days": 0.3,
            "late_handoff_flag": 0, "dependency_flag": 0, "hygiene_flag": 0,
            "delay_severity": 3.0, "story_points_large": 0, "is_bug": 1,
            "stage_is_qa_or_review": 0, "assignee_concurrent_norm": 1.0,
        },
        "expected_root_cause": "assignee_overloaded",
    },
    {
        "id": "S5",
        "name": "Dependency delay — external blocker",
        "raw_context": {
            "issue_id":          "PROJ-201",
            "issue_type":        "story",
            "story_points":      8,
            "assignee":          "david",
            "sprint_id":         "sprint_10",
            "delayed_state":     "in_progress",
            "actual_duration_days": 11,
            "expected_days":     3.0,
            "sprint_start":      "2024-04-12",
            "issue_entered_state": "2024-04-12",
            "assignee_other_tickets_during_delay": [
                {"ticket": "PROJ-200", "state": "done", "story_points": 2},
            ],
            "scope_creep_tickets_in_sprint": 0,
            "prev_stage_delay_days": 0.1,
            "comments": [
                "Blocked waiting for backend API from payments team",
                "Still no response from payments team on the API contract",
                "Dependency on external team is blocking progress",
            ],
        },
        "rf_features": {
            "scope_creep_flag": 0, "assignee_concurrent": 1,
            "assignee_overloaded_flag": 0, "prev_stage_delay_days": 0.1,
            "late_handoff_flag": 0, "dependency_flag": 1, "hygiene_flag": 0,
            "delay_severity": 2.67, "story_points_large": 1, "is_bug": 0,
            "stage_is_qa_or_review": 0, "assignee_concurrent_norm": 0.2,
        },
        "expected_root_cause": "dependency_delay",
    },
]


# ── LLM PROMPT BUILDER ────────────────────────────────────────────────────────

def build_prompt(scenario: dict) -> str:
    ctx = scenario["raw_context"]

    other_tickets = ctx.get("assignee_other_tickets_during_delay", [])
    other_tickets_str = ""
    if other_tickets:
        other_tickets_str = f"""
The assignee was active on {len(other_tickets)} other tickets during this delay:
{json.dumps(other_tickets, indent=2)}
"""

    comments = ctx.get("comments", [])
    comments_str = ""
    if comments:
        comments_str = f"""
Comments on this ticket:
{chr(10).join(f'- {c}' for c in comments)}
"""

    scope_str = ""
    if ctx.get("scope_creep_tickets_in_sprint", 0) > 0:
        scope_str = f"""
Sprint scope creep: {ctx['scope_creep_tickets_in_sprint']} tickets added after sprint start.
Original sprint capacity: {ctx.get('sprint_original_capacity', 'unknown')} story points.
Current sprint load: {ctx.get('sprint_current_load', 'unknown')} story points.
"""

    history_str = ""
    if ctx.get("assignee_sprint_history"):
        h = ctx["assignee_sprint_history"]
        history_str = f"""
Assignee historical pattern:
- Flagged in {h['sprints_flagged']} of {h['total_sprints']} sprints
- Average concurrent tickets: {h['avg_concurrent_tickets']}
- Average delay: {h['avg_delay_days']} days
"""

    prev_str = ""
    if ctx.get("prev_stage_delay_days", 0) > 2:
        prev_str = f"""
Previous stage ({ctx.get('prev_stage', 'unknown')}) was also delayed:
- Took {ctx.get('prev_stage_duration_days', 'unknown')} days vs expected {ctx.get('prev_stage_expected_days', 'unknown')} days
"""

    return f"""You are an expert engineering manager analysing a sprint delay.

DELAYED ISSUE:
- Issue: {ctx['issue_id']} ({ctx['issue_type']}, {ctx['story_points']} story points)
- Assignee: {ctx['assignee']}
- Sprint: {ctx['sprint_id']} (started {ctx['sprint_start']})
- Delayed stage: {ctx['delayed_state']}
- Actual time in stage: {ctx['actual_duration_days']} days
- Expected time (baseline median): {ctx['expected_days']} days
- Over by: {ctx['actual_duration_days'] - ctx['expected_days']:.1f} days
{other_tickets_str}{comments_str}{scope_str}{history_str}{prev_str}

Based on this data, answer the following:

1. ROOT CAUSE: What is the single most likely root cause of this delay?
   Choose exactly one from: assignee_overloaded, scope_creep, late_handoff, dependency_delay, hygiene_issue
   
2. CONFIDENCE: How confident are you? (high / medium / low)

3. REASONING: In 2-3 sentences, explain WHY you chose this root cause based on the data above.

4. RECOMMENDATION: Give one specific, actionable recommendation for the manager to prevent this in the next sprint.

Respond in this exact JSON format:
{{
  "root_cause": "<one of the five categories>",
  "confidence": "<high|medium|low>",
  "reasoning": "<2-3 sentence explanation>",
  "recommendation": "<one specific action>"
}}"""


# ── MODEL 1: CLAUDE ───────────────────────────────────────────────────────────

def run_claude(scenario: dict) -> dict:
    import urllib.request
    prompt = build_prompt(scenario)
    payload = json.dumps({
        "model": "claude-sonnet-4-20250514",
        "max_tokens": 500,
        "messages": [{"role": "user", "content": prompt}]
    }).encode()

    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read())
            text = data["content"][0]["text"]
            # Extract JSON from response
            import re
            match = re.search(r'\{.*\}', text, re.DOTALL)
            if match:
                return json.loads(match.group())
            return {"error": "Could not parse JSON from response", "raw": text}
    except Exception as e:
        return {"error": str(e)}


# ── MODEL 2: MISTRAL ──────────────────────────────────────────────────────────

def run_mistral(scenario: dict, api_key: str = None) -> dict:
    """
    Calls Mistral API. Requires MISTRAL_API_KEY environment variable.
    If no key provided, returns a structured placeholder showing
    what the output would look like.
    """
    import os
    key = api_key or os.environ.get("MISTRAL_API_KEY")

    if not key:
        return {
            "root_cause":      "API key required",
            "confidence":      "n/a",
            "reasoning":       "Set MISTRAL_API_KEY environment variable to enable Mistral inference.",
            "recommendation":  "Run: export MISTRAL_API_KEY=your_key_here",
            "model":           "mistral-small-latest",
            "status":          "no_api_key"
        }

    import urllib.request
    prompt = build_prompt(scenario)
    payload = json.dumps({
        "model":       "mistral-small-latest",
        "max_tokens":  500,
        "messages":    [{"role": "user", "content": prompt}],
        "temperature": 0.1,
    }).encode()

    req = urllib.request.Request(
        "https://api.mistral.ai/v1/chat/completions",
        data=payload,
        headers={
            "Content-Type":  "application/json",
            "Authorization": f"Bearer {key}",
        },
        method="POST"
    )

    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data  = json.loads(resp.read())
            text  = data["choices"][0]["message"]["content"]
            import re
            match = re.search(r'\{.*\}', text, re.DOTALL)
            if match:
                result = json.loads(match.group())
                result["model"] = "mistral-small-latest"
                return result
            return {"error": "Could not parse JSON", "raw": text}
    except Exception as e:
        return {"error": str(e)}


# ── MODEL 3: RANDOM FOREST ────────────────────────────────────────────────────

def run_random_forest(scenario: dict, model_path: str = "data/reasoning_engine.pkl") -> dict:
    try:
        with open(model_path, "rb") as f:
            artifact = pickle.load(f)
    except FileNotFoundError:
        return {"error": f"Model not found at {model_path}. Run reasoning_engine.py first."}

    clf     = artifact["classifier"]
    features= scenario["rf_features"]
    keys    = [
        "scope_creep_flag", "assignee_concurrent", "assignee_overloaded_flag",
        "prev_stage_delay_days", "late_handoff_flag", "dependency_flag",
        "hygiene_flag", "delay_severity", "story_points_large",
        "is_bug", "stage_is_qa_or_review", "assignee_concurrent_norm",
    ]
    vec     = np.array([features[k] for k in keys], dtype=np.float32).reshape(1, -1)
    probs   = clf.predict_proba(vec)[0]
    classes = clf.classes_
    top_idx = np.argsort(probs)[::-1]

    root_cause = classes[top_idx[0]]
    confidence_val = probs[top_idx[0]]
    confidence_label = "high" if confidence_val > 0.8 else "medium" if confidence_val > 0.5 else "low"

    # Generate rule-based recommendation
    recommendations = {
        "assignee_overloaded": "Redistribute tickets — assignee has too many concurrent tasks. Reduce load before next sprint.",
        "scope_creep":         "Lock sprint scope at kickoff. Any new tickets go to backlog unless something is removed.",
        "late_handoff":        "Review the previous stage for bottlenecks. Set escalation triggers if handoff exceeds p75.",
        "dependency_delay":    "Identify external dependencies before sprint start. Create a blocker tracking channel.",
        "hygiene_issue":       "Enforce daily ticket updates. Add a standup reminder to update state before the meeting.",
    }

    return {
        "root_cause":      root_cause,
        "confidence":      confidence_label,
        "confidence_score": round(float(confidence_val), 3),
        "top_3": [
            {"cause": classes[i], "score": round(float(probs[i]), 3)}
            for i in top_idx[:3]
        ],
        "reasoning":       f"Random Forest classified based on 12 derived features. "
                           f"Top signals: scope_creep_flag={features['scope_creep_flag']}, "
                           f"assignee_concurrent={features['assignee_concurrent']}, "
                           f"late_handoff_flag={features['late_handoff_flag']}, "
                           f"dependency_flag={features['dependency_flag']}.",
        "recommendation":  recommendations.get(root_cause, "Review sprint data for patterns."),
        "model":           "random_forest",
    }


# ── MODEL 4: ZERO-SHOT CLASSIFIER ────────────────────────────────────────────

def run_zero_shot(scenario: dict) -> dict:
    """
    Zero-shot classification using sentence transformers.
    No API key needed. Encodes the scenario description and
    compares similarity to each root cause label description.
    """
    try:
        from sklearn.metrics.pairwise import cosine_similarity
        from sklearn.feature_extraction.text import TfidfVectorizer
    except ImportError:
        return {"error": "scikit-learn not installed"}

    # Build a text description of the scenario
    ctx = scenario["raw_context"]
    other_count = len(ctx.get("assignee_other_tickets_during_delay", []))
    comments = " ".join(ctx.get("comments", []))
    scope_creep = ctx.get("scope_creep_tickets_in_sprint", 0)
    prev_delay = ctx.get("prev_stage_delay_days", 0)

    scenario_text = f"""
    issue delayed in {ctx['delayed_state']} stage by {ctx['actual_duration_days'] - ctx['expected_days']:.1f} days.
    assignee was working on {other_count} other tickets during the delay.
    sprint had {scope_creep} scope creep tickets added after start.
    previous stage delay was {prev_delay} days.
    comments: {comments}
    """

    # Root cause descriptions as label anchors
    label_descriptions = {
        "assignee_overloaded":
            "assignee working on too many tickets simultaneously overloaded concurrent tasks multiple issues",
        "scope_creep":
            "new tickets added after sprint started scope creep extra work added mid sprint capacity exceeded",
        "late_handoff":
            "previous stage took too long delayed handoff upstream bottleneck code review delay",
        "dependency_delay":
            "blocked waiting external team dependency blocker third party waiting on someone else",
        "hygiene_issue":
            "ticket not updated stale state batch update not tracking progress hygiene problem",
    }

    # Use TF-IDF cosine similarity as a lightweight zero-shot proxy
    all_texts = [scenario_text] + list(label_descriptions.values())
    vectorizer = TfidfVectorizer(ngram_range=(1, 2)).fit(all_texts)

    scenario_vec  = vectorizer.transform([scenario_text])
    label_vecs    = vectorizer.transform(list(label_descriptions.values()))
    similarities  = cosine_similarity(scenario_vec, label_vecs)[0]

    labels        = list(label_descriptions.keys())
    top_idx       = np.argsort(similarities)[::-1]
    root_cause    = labels[top_idx[0]]
    score         = similarities[top_idx[0]]
    confidence    = "high" if score > 0.3 else "medium" if score > 0.15 else "low"

    return {
        "root_cause":   root_cause,
        "confidence":   confidence,
        "similarity_score": round(float(score), 3),
        "top_3": [
            {"cause": labels[i], "score": round(float(similarities[i]), 3)}
            for i in top_idx[:3]
        ],
        "reasoning":    f"Zero-shot TF-IDF similarity matched scenario description to '{root_cause}' "
                        f"with similarity score {score:.3f}. No training data required.",
        "recommendation": "Zero-shot classifier — use LLM or trained model for recommendations.",
        "model":        "zero_shot_tfidf",
    }


# ── COMPARISON RUNNER ─────────────────────────────────────────────────────────

def run_comparison(models_to_run: list = None):
    if models_to_run is None:
        models_to_run = ["claude", "mistral", "rf", "zero_shot"]

    print("\n" + "="*80)
    print("  MODEL COMPARISON — Root Cause Classification")
    print("="*80)

    all_results = []

    for scenario in SCENARIOS:
        print(f"\n{'─'*80}")
        print(f"  {scenario['id']}: {scenario['name']}")
        print(f"  Expected: {scenario['expected_root_cause']}")
        print(f"{'─'*80}")

        results = {"scenario": scenario["id"], "name": scenario["name"],
                   "expected": scenario["expected_root_cause"], "models": {}}

        for model_name in models_to_run:
            print(f"\n  [{model_name.upper()}]")

            if model_name == "claude":
                result = run_claude(scenario)
            elif model_name == "mistral":
                result = run_mistral(scenario)
            elif model_name == "rf":
                result = run_random_forest(scenario)
            elif model_name == "zero_shot":
                result = run_zero_shot(scenario)
            else:
                result = {"error": f"Unknown model: {model_name}"}

            results["models"][model_name] = result

            if "error" in result:
                print(f"  Error: {result['error']}")
            else:
                correct = "✅" if result.get("root_cause") == scenario["expected_root_cause"] else "❌"
                print(f"  Root cause   : {result.get('root_cause', 'n/a')} {correct}")
                print(f"  Confidence   : {result.get('confidence', 'n/a')}")
                print(f"  Reasoning    : {result.get('reasoning', 'n/a')[:120]}...")
                print(f"  Recommendation: {result.get('recommendation', 'n/a')[:100]}...")

        all_results.append(results)

    # ── Summary table ─────────────────────────────────────────────────────────
    print(f"\n{'='*80}")
    print("  SUMMARY — Correct Classifications")
    print(f"{'='*80}")
    print(f"\n{'Scenario':<40} ", end="")
    for m in models_to_run:
        print(f"{m.upper():<14}", end="")
    print()
    print("-" * (40 + 14 * len(models_to_run)))

    scores = {m: 0 for m in models_to_run}
    for r in all_results:
        print(f"{r['name'][:38]:<40} ", end="")
        for m in models_to_run:
            result = r["models"].get(m, {})
            rc = result.get("root_cause", "error")
            correct = rc == r["expected"]
            if correct:
                scores[m] += 1
            print(f"{'✅' if correct else '❌':<14}", end="")
        print()

    print("-" * (40 + 14 * len(models_to_run)))
    print(f"{'ACCURACY':<40} ", end="")
    for m in models_to_run:
        acc = f"{scores[m]}/{len(SCENARIOS)}"
        print(f"{acc:<14}", end="")
    print()

    # Save results
    with open("data/model_comparison_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nFull results saved to data/model_comparison_results.json")

    return all_results


# ── MAIN ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["claude", "mistral", "rf", "zero_shot", "llm"],
                        help="Run only this model (default: all)")
    args = parser.parse_args()

    if args.model == "llm":
        models = ["claude", "mistral"]
    elif args.model:
        models = [args.model]
    else:
        models = ["claude", "mistral", "rf", "zero_shot"]

    run_comparison(models)
