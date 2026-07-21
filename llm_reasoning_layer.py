"""
llm_reasoning_layer.py
-----------------------
Takes the Random Forest classification + raw sprint context
and generates a natural language explanation using an LLM.

Two backends supported:
  - Claude  (Anthropic API) — for POC/development
  - Mistral (self-hosted)   — for production (same code, different endpoint)

Swap between them by setting LLM_BACKEND environment variable:
  export LLM_BACKEND=claude    # default
  export LLM_BACKEND=mistral
  export MISTRAL_BASE_URL=http://your-server:11434  # for self-hosted

Usage:
  from llm_reasoning_layer import explain_root_cause
  result = explain_root_cause(rf_result, context)
"""

import os
import json
import urllib.request
import urllib.error


# ── CONFIG ────────────────────────────────────────────────────────────────────

BACKEND      = os.environ.get("LLM_BACKEND", "claude")
MISTRAL_URL  = os.environ.get("MISTRAL_BASE_URL", "https://api.mistral.ai")
MISTRAL_KEY  = os.environ.get("MISTRAL_API_KEY", "")


# ── PROMPT BUILDER ────────────────────────────────────────────────────────────

def build_explanation_prompt(rf_result: dict, context: dict) -> str:
    """
    Builds a prompt that gives the LLM:
    1. The RF classification (what happened)
    2. The raw sprint context (why it happened)
    Asks for: reasoning + recommendation + one-line summary
    """
    root_cause   = rf_result.get("root_cause", "unknown")
    confidence   = rf_result.get("confidence_score", rf_result.get("confidence", "unknown"))
    assignee     = context.get("assignee", "the assignee")
    stage        = context.get("delayed_state", "unknown stage")
    actual_days  = context.get("actual_duration_days", "?")
    expected_days= context.get("expected_days", "?")
    over_by      = round(float(actual_days) - float(expected_days), 1) if actual_days and expected_days else "?"
    issue_id     = context.get("issue_id", "unknown")
    issue_type   = context.get("issue_type", "ticket")
    sprint_id    = context.get("sprint_id", "this sprint")

    # Build context details
    other_tickets = context.get("assignee_other_tickets_during_delay", [])
    comments      = context.get("comments", [])
    scope_creep   = context.get("scope_creep_tickets_in_sprint", 0)
    prev_delay    = context.get("prev_stage_delay_days", 0)
    history       = context.get("assignee_sprint_history", {})

    context_lines = []
    if other_tickets:
        total_sp = sum(t.get("story_points", 0) for t in other_tickets)
        context_lines.append(
            f"- {assignee} was active on {len(other_tickets)} other tickets "
            f"({total_sp} story points total) during the delay window"
        )
    if scope_creep > 0:
        orig = context.get("sprint_original_capacity", "?")
        curr = context.get("sprint_current_load", "?")
        context_lines.append(
            f"- {scope_creep} tickets were added to the sprint after it started "
            f"(capacity went from {orig} to {curr} story points)"
        )
    if prev_delay and float(prev_delay) > 2:
        prev_stage = context.get("prev_stage", "the previous stage")
        context_lines.append(
            f"- {prev_stage} handed off late — took {context.get('prev_stage_duration_days', '?')}d "
            f"vs expected {context.get('prev_stage_expected_days', '?')}d"
        )
    if comments:
        context_lines.append(f"- Comments: {' | '.join(comments[:3])}")
    if history:
        context_lines.append(
            f"- {assignee} has been flagged in {history.get('sprints_flagged', '?')} of "
            f"{history.get('total_sprints', '?')} recent sprints"
        )

    context_str = "\n".join(context_lines) if context_lines else "- No additional context available"

    root_cause_labels = {
        "assignee_overloaded": "Assignee Overloaded",
        "scope_creep":         "Scope Creep",
        "late_handoff":        "Late Handoff",
        "dependency_delay":    "Dependency Delay",
        "hygiene_issue":       "Hygiene Issue",
    }
    root_cause_label = root_cause_labels.get(root_cause, root_cause.replace("_", " ").title())

    return f"""You are an expert engineering manager writing a sprint retrospective report.

A machine learning model has classified the root cause of a sprint delay.
Your job is to explain this classification in plain English for the engineering manager.

CLASSIFICATION:
- Root cause: {root_cause_label}
- Confidence: {confidence}
- Issue: {issue_id} ({issue_type}) in {sprint_id}
- Stage delayed: {stage}
- Actual time: {actual_days} days (expected: {expected_days} days, over by: {over_by} days)

SUPPORTING DATA:
{context_str}

Write a response in this exact JSON format:
{{
  "root_cause_label": "{root_cause_label}",
  "one_line_summary": "<one sentence, max 20 words, what happened>",
  "reasoning": "<2-3 sentences explaining why this root cause was identified, referencing the specific data above>",
  "recommendation": "<one specific, actionable recommendation with a named owner if possible>",
  "severity": "<high|medium|low based on how urgently this needs attention>"
}}

Be specific. Reference actual numbers and names from the data. Do not be generic."""


# ── CLAUDE BACKEND ────────────────────────────────────────────────────────────

def _call_claude(prompt: str) -> dict:
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        return {"error": "ANTHROPIC_API_KEY not set"}

    payload = json.dumps({
        "model":      "claude-sonnet-4-20250514",
        "max_tokens": 600,
        "messages":   [{"role": "user", "content": prompt}]
    }).encode()

    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=payload,
        headers={
            "Content-Type":      "application/json",
            "x-api-key":         api_key,
            "anthropic-version": "2023-06-01",
        },
        method="POST"
    )

    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read())
        text = data["content"][0]["text"]
        import re
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if match:
            return json.loads(match.group())
        return {"error": "Could not parse JSON", "raw": text}


# ── MISTRAL BACKEND ───────────────────────────────────────────────────────────

def _call_mistral(prompt: str) -> dict:
    """
    Works with both Mistral API (cloud) and self-hosted Mistral via Ollama.
    Set MISTRAL_BASE_URL to your self-hosted endpoint.
    """
    if not MISTRAL_KEY and "api.mistral.ai" in MISTRAL_URL:
        return {
            "error": "MISTRAL_API_KEY not set",
            "note":  "Set MISTRAL_API_KEY env var or point MISTRAL_BASE_URL to self-hosted instance"
        }

    payload = json.dumps({
        "model":       "mistral-small-latest",
        "max_tokens":  600,
        "temperature": 0.1,
        "messages":    [{"role": "user", "content": prompt}]
    }).encode()

    headers = {"Content-Type": "application/json"}
    if MISTRAL_KEY:
        headers["Authorization"] = f"Bearer {MISTRAL_KEY}"

    req = urllib.request.Request(
        f"{MISTRAL_URL}/v1/chat/completions",
        data=payload,
        headers=headers,
        method="POST"
    )

    with urllib.request.urlopen(req, timeout=30) as resp:
        data  = json.loads(resp.read())
        text  = data["choices"][0]["message"]["content"]
        import re
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if match:
            return json.loads(match.group())
        return {"error": "Could not parse JSON", "raw": text}


# ── FALLBACK — RF ONLY ────────────────────────────────────────────────────────

def _fallback_explanation(rf_result: dict, context: dict) -> dict:
    """
    Used when no LLM is available.
    Returns a structured explanation built from RF output + rules.
    Better than nothing, but not as good as LLM.
    """
    root_cause = rf_result.get("root_cause", "unknown")
    assignee   = context.get("assignee", "the assignee")
    stage      = context.get("delayed_state", "this stage")

    summaries = {
        "assignee_overloaded": f"{assignee} was working on too many concurrent tickets during the delay.",
        "scope_creep":         f"New tickets were added to the sprint after it started, overloading capacity.",
        "late_handoff":        f"The previous stage took too long, leaving {stage} to start late.",
        "dependency_delay":    f"An external dependency blocked progress on this ticket.",
        "hygiene_issue":       f"Ticket state was not updated promptly — the delay may not reflect actual work time.",
    }
    recommendations = {
        "assignee_overloaded": f"Reduce {assignee}'s concurrent ticket load. Cap at 3 in-progress tickets per sprint.",
        "scope_creep":         "Enforce scope freeze after sprint day 1. New tickets go to backlog.",
        "late_handoff":        f"Set escalation alert if {stage.replace('_',' ')} wait exceeds baseline median.",
        "dependency_delay":    "Identify and resolve external dependencies before sprint planning.",
        "hygiene_issue":       "Enforce daily ticket state updates. Add standup reminder.",
    }

    return {
        "root_cause_label": root_cause.replace("_", " ").title(),
        "one_line_summary": summaries.get(root_cause, "Delay detected in this sprint."),
        "reasoning":        f"Classification based on 12 structured signals from sprint data. "
                            f"Primary signals: {', '.join(str(k)+'='+str(v) for k,v in list(rf_result.get('rf_features_summary', {}).items())[:3])}.",
        "recommendation":   recommendations.get(root_cause, "Review sprint data for patterns."),
        "severity":         "high" if rf_result.get("confidence_score", 0) > 0.8 else "medium",
        "source":           "fallback_rules",
    }


# ── MAIN FUNCTION ─────────────────────────────────────────────────────────────

def explain_root_cause(rf_result: dict, context: dict) -> dict:
    """
    Main entry point. Takes RF classification + raw context,
    returns a structured explanation from the LLM.

    Falls back gracefully if LLM is unavailable.

    Args:
        rf_result: output from reasoning_engine.classify_root_cause()
        context:   raw issue context dict (issue_id, assignee, states, etc.)

    Returns:
        {
            "root_cause_label":  "Assignee Overloaded",
            "one_line_summary":  "Gokul had 5 concurrent tickets during the QA delay.",
            "reasoning":         "...",
            "recommendation":    "...",
            "severity":          "high",
            "source":            "claude" | "mistral" | "fallback_rules"
        }
    """
    prompt = build_explanation_prompt(rf_result, context)

    try:
        if BACKEND == "mistral":
            result = _call_mistral(prompt)
        else:
            result = _call_claude(prompt)

        if "error" not in result:
            result["source"] = BACKEND
            return result
        else:
            print(f"  LLM error ({BACKEND}): {result.get('error')} — using fallback")
            result = _fallback_explanation(rf_result, context)
            return result

    except Exception as e:
        print(f"  LLM call failed: {e} — using fallback")
        return _fallback_explanation(rf_result, context)


# ── DEMO ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.insert(0, '/tmp/model_test')

    # Load RF model
    import pickle, numpy as np
    with open("data/reasoning_engine.pkl", "rb") as f:
        rf_artifact = pickle.load(f)

    test_cases = [
        {
            "name": "Gokul's example",
            "rf_features": {
                "scope_creep_flag": 0, "assignee_concurrent": 5,
                "assignee_overloaded_flag": 1, "prev_stage_delay_days": 0.5,
                "late_handoff_flag": 0, "dependency_flag": 0, "hygiene_flag": 0,
                "delay_severity": 2.0, "story_points_large": 0, "is_bug": 1,
                "stage_is_qa_or_review": 1, "assignee_concurrent_norm": 1.0,
            },
            "context": {
                "issue_id": "PROJ-123", "issue_type": "bug",
                "assignee": "gokul", "sprint_id": "sprint_05",
                "delayed_state": "qa", "actual_duration_days": 6,
                "expected_days": 2.0, "sprint_start": "2024-02-01",
                "assignee_other_tickets_during_delay": [
                    {"ticket": "PROJ-118", "state": "in_progress", "story_points": 5},
                    {"ticket": "PROJ-119", "state": "in_progress", "story_points": 3},
                    {"ticket": "PROJ-120", "state": "code_review", "story_points": 2},
                    {"ticket": "PROJ-121", "state": "in_progress", "story_points": 8},
                    {"ticket": "PROJ-122", "state": "in_progress", "story_points": 3},
                ],
            }
        },
        {
            "name": "Scope creep",
            "rf_features": {
                "scope_creep_flag": 1, "assignee_concurrent": 2,
                "assignee_overloaded_flag": 0, "prev_stage_delay_days": 0.2,
                "late_handoff_flag": 0, "dependency_flag": 0, "hygiene_flag": 0,
                "delay_severity": 2.0, "story_points_large": 1, "is_bug": 0,
                "stage_is_qa_or_review": 0, "assignee_concurrent_norm": 0.4,
            },
            "context": {
                "issue_id": "PROJ-145", "issue_type": "story",
                "assignee": "alice", "sprint_id": "sprint_06",
                "delayed_state": "in_progress", "actual_duration_days": 9,
                "expected_days": 3.0, "sprint_start": "2024-02-15",
                "scope_creep_tickets_in_sprint": 3,
                "sprint_original_capacity": 20,
                "sprint_current_load": 33,
            }
        },
        {
            "name": "Dependency delay",
            "rf_features": {
                "scope_creep_flag": 0, "assignee_concurrent": 1,
                "assignee_overloaded_flag": 0, "prev_stage_delay_days": 0.1,
                "late_handoff_flag": 0, "dependency_flag": 1, "hygiene_flag": 0,
                "delay_severity": 2.67, "story_points_large": 1, "is_bug": 0,
                "stage_is_qa_or_review": 0, "assignee_concurrent_norm": 0.2,
            },
            "context": {
                "issue_id": "PROJ-201", "issue_type": "story",
                "assignee": "david", "sprint_id": "sprint_10",
                "delayed_state": "in_progress", "actual_duration_days": 11,
                "expected_days": 3.0,
                "comments": [
                    "Blocked waiting for backend API from payments team",
                    "Still no response from payments team on the API contract",
                ],
            }
        },
    ]

    for tc in test_cases:
        print(f"\n{'='*60}")
        print(f"  {tc['name']}")
        print(f"{'='*60}")

        # Step 1 — RF classification
        from reasoning_engine import classify_root_cause, features_to_vector
        features_vec = features_to_vector(tc["rf_features"]).reshape(1, -1)
        probs        = rf_artifact["classifier"].predict_proba(features_vec)[0]
        classes      = rf_artifact["classifier"].classes_
        top_idx      = np.argsort(probs)[::-1]
        rf_result = {
            "root_cause":      classes[top_idx[0]],
            "confidence":      "high" if probs[top_idx[0]] > 0.8 else "medium",
            "confidence_score": round(float(probs[top_idx[0]]), 3),
        }
        print(f"\n  [RF] Root cause: {rf_result['root_cause']} ({rf_result['confidence_score']*100:.0f}%)")

        # Step 2 — LLM explanation
        print(f"  [LLM] Generating explanation via {BACKEND}...")
        explanation = explain_root_cause(rf_result, tc["context"])

        print(f"\n  Root cause    : {explanation.get('root_cause_label')}")
        print(f"  Summary       : {explanation.get('one_line_summary')}")
        print(f"  Reasoning     : {explanation.get('reasoning')}")
        print(f"  Recommendation: {explanation.get('recommendation')}")
        print(f"  Severity      : {explanation.get('severity')}")
        print(f"  Source        : {explanation.get('source')}")
