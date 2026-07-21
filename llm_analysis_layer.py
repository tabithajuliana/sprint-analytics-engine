"""
llm_analysis_layer.py
----------------------
Sprint-level deep analysis using LLM.

Unlike llm_reasoning_layer.py (which explains one flagged issue at a time),
this module reasons about the WHOLE sprint — surfacing WHY patterns exist,
second-level causes, and specific actionable recommendations.

This is the "yellow box" section Shalinee described:
  "QA is consistently the last bottleneck before release"
  "There was only one reviewer in the sprint — maybe he was overloaded"
  "The why behind the cycle time, not just the what"

Backends:
  Claude  (default, POC)    — export ANTHROPIC_API_KEY=...
  Mistral (production)      — export LLM_BACKEND=mistral
                               export MISTRAL_BASE_URL=http://server:11434

Usage:
  from llm_analysis_layer import analyse_sprint_with_llm
  llm_result = analyse_sprint_with_llm(sprint_result)
"""

import os
import json
import re
import urllib.request
import urllib.error
from collections import Counter

BACKEND     = os.environ.get("LLM_BACKEND", "claude")
MISTRAL_URL = os.environ.get("MISTRAL_BASE_URL", "https://api.mistral.ai")
MISTRAL_KEY = os.environ.get("MISTRAL_API_KEY", "")


# ── PROMPT BUILDER ────────────────────────────────────────────────────────────

def build_sprint_analysis_prompt(sprint_result: dict) -> str:
    """
    Builds a rich prompt with the full sprint context.
    Asks LLM for deep WHY analysis, not just data summaries.
    """
    dr          = sprint_result.get("delivery_rate_pct", 0)
    hygiene     = sprint_result.get("hygiene_score", 0)
    sprint_id   = sprint_result.get("sprint_id", "this sprint")
    start       = sprint_result.get("sprint_start", "")
    end         = sprint_result.get("sprint_end", "")
    committed   = sprint_result.get("total_committed", 0)
    delivered   = sprint_result.get("total_delivered", 0)
    missed      = sprint_result.get("missed_items", [])
    flagged     = sprint_result.get("flagged_with_causes", [])
    scope_creep = sprint_result.get("scope_creep_issues", [])
    rc_summary  = sprint_result.get("root_cause_summary", {})
    stage_anal  = sprint_result.get("stage_analysis", [])
    hygiene_iss = sprint_result.get("hygiene_issues", [])

    # ── Build structured context sections ────────────────────────────────────

    # Stage breakdown
    stage_lines = []
    for s in stage_anal:
        status = "BOTTLENECK" if s["is_bottleneck"] else "on time"
        stage_lines.append(
            f"  - {s['stage']}: median {s['median_days']}d "
            f"(expected {s['median_days'] - s.get('delay_vs_median', 0):.1f}d — "
            f"{status})"
        )
    stage_str = "\n".join(stage_lines) if stage_lines else "  No stage data"

    # Root cause breakdown
    total_rc = sum(rc_summary.values()) if rc_summary else 0
    rc_lines = []
    for cause, count in sorted(rc_summary.items(), key=lambda x: -x[1]):
        pct = round(count / total_rc * 100) if total_rc else 0
        rc_lines.append(f"  - {cause.replace('_', ' ')}: {count} issues ({pct}%)")
    rc_str = "\n".join(rc_lines) if rc_lines else "  No root cause data"

    # Assignee patterns — who keeps appearing in flagged and missed
    flagged_assignees = Counter(f["assignee"] for f in flagged if f.get("assignee"))
    missed_assignees  = Counter(m["assignee"] for m in missed  if m.get("assignee"))
    all_assignees     = set(list(flagged_assignees.keys()) + list(missed_assignees.keys()))

    assignee_lines = []
    for a in sorted(all_assignees, key=lambda x: -(flagged_assignees.get(x, 0) + missed_assignees.get(x, 0))):
        if a == "Unassigned":
            continue
        f_count = flagged_assignees.get(a, 0)
        m_count = missed_assignees.get(a, 0)
        if f_count > 0 or m_count > 0:
            assignee_lines.append(
                f"  - {a}: {f_count} delayed issues, {m_count} missed tickets"
            )
    assignee_str = "\n".join(assignee_lines[:8]) if assignee_lines else "  No assignee patterns"

    # Where tickets are getting stuck
    stuck_states = Counter(m["stuck_at"] for m in missed)
    stuck_str = ", ".join(
        f"{state.replace('_',' ')} ({count})"
        for state, count in stuck_states.most_common(5)
    )

    # Top delayed issues with context
    delayed_lines = []
    for f in flagged[:8]:
        delayed_lines.append(
            f"  - {f['issue_id']} | {f.get('title','')[:50]} | "
            f"assignee: {f.get('assignee','?')} | "
            f"stage: {f['state']} | "
            f"+{f['over_by']}d over expected | "
            f"classified as: {f['root_cause'].replace('_',' ')}"
        )
    delayed_str = "\n".join(delayed_lines) if delayed_lines else "  No delayed issues"

    # Scope creep pattern
    sc_delivered    = sum(1 for s in scope_creep if s.get("delivered"))
    sc_not_delivered= len(scope_creep) - sc_delivered
    sc_late_days    = sorted([s.get("days_late", 0) for s in scope_creep], reverse=True)
    sc_avg_late     = round(sum(sc_late_days)/len(sc_late_days), 1) if sc_late_days else 0

    return f"""You are an expert engineering manager analysing a sprint retrospective.

Your job is NOT to repeat the data — the manager already sees the numbers.
Your job is to explain WHY the patterns exist, surface second-level causes,
and give specific recommendations that the data alone cannot tell you.

SPRINT: {sprint_id}  ({start} to {end})

WHAT HAPPENED (data summary):
- Delivery rate: {dr}% ({delivered}/{committed} tickets)
- Hygiene score: {hygiene}/100
- Scope creep: {len(scope_creep)} tickets added after sprint start
  (avg {sc_avg_late} days late, {sc_not_delivered} of these were NOT delivered)
- Carryover: {len(missed)} tickets

WORKFLOW STAGE BREAKDOWN:
{stage_str}

WHERE MISSED TICKETS GOT STUCK:
  {stuck_str}

ROOT CAUSE CLASSIFICATION (from ML model):
{rc_str}

ASSIGNEE PATTERNS (flagged delays + missed tickets per person):
{assignee_str}

TOP DELAYED ISSUES:
{delayed_str}

---

Based on ALL of the above, answer these questions deeply. Do NOT just repeat the numbers.
Reason about combinations of signals. Think like an engineering manager who has seen 
hundreds of sprints. Surface what is NOT obvious from the data alone.

Respond in this exact JSON format:
{{
  "pattern_summary": "<2-3 sentences. The most important non-obvious insight about this sprint. This is the first thing the manager reads. Make it specific — name actual stages, assignees, or ticket patterns. Example style: 'QA was the final bottleneck for the third sprint running, but the root cause is upstream — development consistently finishes tickets in the last 3 days of the sprint, leaving QA no runway to complete testing before the deadline.'>",
  
  "bottleneck_why": "<2-3 sentences explaining WHY the primary bottleneck stage is slow. Go beyond 'it took X days'. What is causing the backup? Is it upstream handoff timing? Specific assignees? Type of work? Lack of capacity?>",
  
  "delivery_why": "<2-3 sentences explaining WHY delivery rate is what it is. Consider scope creep volume, assignee overload patterns, where tickets get stuck. Name specific patterns — e.g. 'X% of missed tickets belonged to 2 assignees who were each handling Y concurrent tasks'>",
  
  "assignee_insight": "<2-3 sentences about the most important assignee pattern. Who is the biggest risk? Is this overload, scope management, or something structural? Be specific with names from the data.>",
  
  "scope_creep_insight": "<2 sentences about the scope creep pattern. Were these hotfixes and production issues (reactive work) or planned features added late? What does the delivery rate of scope creep tickets tell you?>",
  
  "next_sprint_actions": [
    "<specific action 1 — what exactly to do, who owns it, what outcome to expect>",
    "<specific action 2>",
    "<specific action 3>"
  ]
}}

Be specific. Use names, numbers, and ticket patterns from the data above.
Do not be generic. A manager who reads this should learn something they could not see just from the numbers."""


# ── CLAUDE BACKEND ────────────────────────────────────────────────────────────

def _call_claude(prompt: str) -> dict:
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        return {"error": "ANTHROPIC_API_KEY not set"}

    payload = json.dumps({
        "model":      "claude-sonnet-4-20250514",
        "max_tokens": 1200,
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

    with urllib.request.urlopen(req, timeout=45) as resp:
        data = json.loads(resp.read())
        text = data["content"][0]["text"]
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if match:
            return json.loads(match.group())
        return {"error": "Could not parse JSON", "raw": text}


# ── MISTRAL BACKEND ───────────────────────────────────────────────────────────

def _call_mistral(prompt: str) -> dict:
    key = MISTRAL_KEY or os.environ.get("MISTRAL_API_KEY", "")

    if not key and "api.mistral.ai" in MISTRAL_URL:
        return {"error": "MISTRAL_API_KEY not set — set env var or use self-hosted"}

    payload = json.dumps({
        "model":       "mistral-small-latest",
        "max_tokens":  1200,
        "temperature": 0.2,
        "messages":    [{"role": "user", "content": prompt}],
    }).encode()

    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"

    req = urllib.request.Request(
        f"{MISTRAL_URL}/v1/chat/completions",
        data=payload,
        headers=headers,
        method="POST"
    )

    with urllib.request.urlopen(req, timeout=45) as resp:
        data  = json.loads(resp.read())
        text  = data["choices"][0]["message"]["content"]
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if match:
            return json.loads(match.group())
        return {"error": "Could not parse JSON", "raw": text}


# ── FALLBACK ──────────────────────────────────────────────────────────────────

def _fallback_analysis(sprint_result: dict) -> dict:
    """
    Rule-based fallback when no LLM is available.
    Better than nothing but not as insightful as LLM.
    """
    dr          = sprint_result.get("delivery_rate_pct", 0)
    flagged     = sprint_result.get("flagged_with_causes", [])
    scope_creep = sprint_result.get("scope_creep_issues", [])
    missed      = sprint_result.get("missed_items", [])
    rc_summary  = sprint_result.get("root_cause_summary", {})
    stage_anal  = sprint_result.get("stage_analysis", [])

    top_bottleneck = stage_anal[0] if stage_anal else {}
    top_stage      = top_bottleneck.get("stage", "unknown stage").replace("_", " ")
    top_rc         = max(rc_summary, key=rc_summary.get) if rc_summary else "unknown"

    flagged_assignees = Counter(f["assignee"] for f in flagged if f.get("assignee") and f["assignee"] != "Unassigned")
    top_assignee      = flagged_assignees.most_common(1)[0] if flagged_assignees else ("unknown", 0)

    stuck_states = Counter(m["stuck_at"] for m in missed)
    top_stuck    = stuck_states.most_common(1)[0][0].replace("_", " ") if stuck_states else "unknown"

    sc_undelivered = sum(1 for s in scope_creep if not s.get("delivered"))

    return {
        "pattern_summary": (
            f"This sprint completed at {dr}% delivery with {top_stage} as the primary bottleneck. "
            f"The ML model classified {rc_summary.get(top_rc, 0)} issues as {top_rc.replace('_', ' ')}, "
            f"with {len(missed)} tickets carrying over to the next sprint."
        ),
        "bottleneck_why": (
            f"{top_stage.title()} ran at {top_bottleneck.get('median_days', '?')}d median — "
            f"significantly over the expected {top_bottleneck.get('median_days', 0) - top_bottleneck.get('delay_vs_median', 0):.1f}d. "
            f"This stage had {top_bottleneck.get('flagged_count', 0)} issues exceeding the threshold."
        ),
        "delivery_why": (
            f"{len(scope_creep)} tickets were added after sprint start, "
            f"of which {sc_undelivered} were not delivered. "
            f"Most missed tickets got stuck in {top_stuck}."
        ),
        "assignee_insight": (
            f"{top_assignee[0]} had the most delayed issues this sprint ({top_assignee[1]}). "
            f"Review their current workload before next sprint planning."
        ),
        "scope_creep_insight": (
            f"{len(scope_creep)} tickets were added mid-sprint. "
            f"{sc_undelivered} of these were not delivered, suggesting scope was added "
            f"too late to complete within the sprint window."
        ),
        "next_sprint_actions": [
            f"Lock sprint scope on day 1. Any new tickets go to backlog unless a committed ticket is removed.",
            f"Review {top_assignee[0]}'s workload — they had the most delayed issues this sprint.",
            f"Add capacity to {top_stage} — this has been the primary bottleneck.",
        ],
        "source": "fallback_rules"
    }


# ── MAIN ENTRY POINT ──────────────────────────────────────────────────────────

def analyse_sprint_with_llm(sprint_result: dict) -> dict:
    """
    Main entry point. Takes the full sprint analysis result dict
    and returns a structured LLM analysis.

    Args:
        sprint_result: output from analyse_single_sprint()

    Returns:
        {
          "pattern_summary":    "...",
          "bottleneck_why":     "...",
          "delivery_why":       "...",
          "assignee_insight":   "...",
          "scope_creep_insight": "...",
          "next_sprint_actions": [...],
          "source": "claude" | "mistral" | "fallback_rules"
        }
    """
    prompt = build_sprint_analysis_prompt(sprint_result)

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
            return _fallback_analysis(sprint_result)

    except Exception as e:
        print(f"  LLM call failed: {e} — using fallback")
        return _fallback_analysis(sprint_result)


# ── DEMO ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.insert(0, '.')

    exec(open('single_sprint_report.py').read().split("if __name__")[0])

    import pickle
    with open("data/reasoning_engine.pkl", "rb") as f:
        reasoning = pickle.load(f)

    import json as _json
    with open("data/customer_17_sprint_data.json") as f:
        issues = _json.load(f)

    sprints = ["WMS 2026 May S1", "EXPRESS_MAY_S1"]

    for sprint_id in sprints:
        print(f"\n{'='*60}")
        print(f"  {sprint_id}")
        print(f"{'='*60}")

        sprint_result = analyse_single_sprint(issues, sprint_id, reasoning)

        print(f"  Running LLM analysis via {BACKEND}...")
        llm = analyse_sprint_with_llm(sprint_result)

        print(f"\n  PATTERN SUMMARY:")
        print(f"  {llm.get('pattern_summary','')}")
        print(f"\n  BOTTLENECK WHY:")
        print(f"  {llm.get('bottleneck_why','')}")
        print(f"\n  DELIVERY WHY:")
        print(f"  {llm.get('delivery_why','')}")
        print(f"\n  ASSIGNEE INSIGHT:")
        print(f"  {llm.get('assignee_insight','')}")
        print(f"\n  SCOPE CREEP INSIGHT:")
        print(f"  {llm.get('scope_creep_insight','')}")
        print(f"\n  NEXT SPRINT ACTIONS:")
        for i, a in enumerate(llm.get('next_sprint_actions', []), 1):
            print(f"  {i}. {a}")
        print(f"\n  Source: {llm.get('source','')}")
