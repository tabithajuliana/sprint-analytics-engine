"""
single_sprint_report.py  v2
----------------------------
Three fixes applied:
  Fix 1 — State name normalisation (real Jira → pipeline names)
  Fix 2 — Terminal states excluded from hygiene + only active work states checked
  Fix 3 — Reasoning engine uses normalised state names
"""

import json
import pickle
import argparse
import subprocess
import numpy as np
import pandas as pd
from datetime import datetime
from collections import Counter


# ── FIX 1 — STATE NAME MAPPING ───────────────────────────────────────────────

STATE_MAP = {
    "ready for qa":          "qa",
    "ready_for_qa":          "qa",
    "in qa":                 "qa",
    "in_qa":                 "qa",
    "qa":                    "qa",
    "testing":               "qa",
    "in testing":            "qa",
    "under review qa":       "qa",

    "in development":        "in_progress",
    "in_development":        "in_progress",
    "in progress":           "in_progress",
    "in_progress":           "in_progress",
    "development":           "in_progress",
    "active":                "in_progress",
    "doing":                 "in_progress",
    "wip":                   "in_progress",

    "pr review":             "code_review",
    "pr_review":             "code_review",
    "in review":             "code_review",
    "in_review":             "code_review",
    "code review":           "code_review",
    "code_review":           "code_review",
    "dev done":              "code_review",
    "dev_done":              "code_review",
    "ready for review":      "code_review",
    "peer review":           "code_review",

    "to-do":                 "todo",
    "to do":                 "todo",
    "todo":                  "todo",
    "backlog":               "todo",
    "open":                  "todo",
    "new":                   "todo",
    "ready for development": "todo",
    "ready_for_development": "todo",

    "deployment":            "deployment",
    "deploying":             "deployment",
    "pre prod":              "deployment",
    "pre_prod":              "deployment",
    "staging":               "deployment",
    "uat":                   "deployment",
}

# FIX 2 — terminal states never flagged
TERMINAL_STATES = {
    "done", "released", "closed", "resolved", "complete",
    "completed", "deployed", "shipped", "cancelled", "rejected",
    "wont fix", "wont_fix", "duplicate", "invalid",
}

# Only check hygiene on states where active work is expected
ACTIVE_WORK_STATES = {"in_progress", "code_review", "qa", "deployment"}


def normalise_state(raw: str) -> str:
    if not raw:
        return raw
    return STATE_MAP.get(raw.lower().strip(), raw.lower().strip())


def is_terminal(state: str) -> bool:
    return bool(state) and state.lower().strip() in TERMINAL_STATES


# ── HELPERS ───────────────────────────────────────────────────────────────────

def parse_date(d):
    if not d:
        return None
    for fmt in ["%Y-%m-%d", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S",
                "%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%d %H:%M:%S.%f"]:
        try:
            return datetime.strptime(str(d)[:26], fmt)
        except:
            continue
    return None


# ── ANALYSER ──────────────────────────────────────────────────────────────────

def analyse_single_sprint(issues: list, sprint_id: str,
                           reasoning_artifact=None) -> dict:

    sprint_issues = [i for i in issues if i.get("sprint_id") == sprint_id]
    if not sprint_issues:
        return {"error": f"Sprint {sprint_id} not found"}

    sprint_start = sprint_issues[0].get("sprint_start")
    sprint_end   = sprint_issues[0].get("sprint_end")

    # ── 1. COMMITTED VS DELIVERED ─────────────────────────────────────────────
    committed       = [i for i in sprint_issues if i.get("committed")]
    delivered_list  = [i for i in sprint_issues if i.get("delivered")]
    total_committed = len(committed)
    total_delivered = len(delivered_list)
    delivery_rate   = round(total_delivered / total_committed * 100, 1) \
                      if total_committed else 0
    sp_committed    = sum(i.get("story_points", 0) for i in committed)
    sp_delivered    = sum(i.get("story_points", 0) for i in delivered_list)

    by_type = {}
    for issue in sprint_issues:
        t = issue.get("type", "unknown")
        if t not in by_type:
            by_type[t] = {"committed": 0, "delivered": 0}
        if issue.get("committed"):
            by_type[t]["committed"] += 1
        if issue.get("delivered"):
            by_type[t]["delivered"] += 1
    for t in by_type:
        c = by_type[t]["committed"]
        d = by_type[t]["delivered"]
        by_type[t]["miss_rate_pct"] = round((1 - d/c)*100, 1) if c else 0

    # ── 2. SCOPE CREEP ────────────────────────────────────────────────────────
    scope_creep_issues = []
    if sprint_start:
        sprint_start_dt = parse_date(sprint_start)
        for issue in sprint_issues:
            states = issue.get("states", [])
            if states:
                first = parse_date(states[0].get("entered"))
                if first and sprint_start_dt:
                    days_late = (first - sprint_start_dt).days
                    if days_late > 1:
                        scope_creep_issues.append({
                            "issue_id":     issue.get("issue_id"),
                            "title":        issue.get("summary", issue.get("title", "")),
                            "type":         issue.get("type"),
                            "story_points": issue.get("story_points"),
                            "assignee":     issue.get("assignee"),
                            "days_late":    days_late,
                            "delivered":    issue.get("delivered"),
                        })

    # ── 3. STAGE DELAY ANALYSIS ───────────────────────────────────────────────
    DEFAULT_MEDIANS = {
        "todo":        1.0,
        "in_progress": 3.0,
        "code_review": 2.0,
        "qa":          2.5,
        "deployment":  1.0,
    }

    stage_durations  = {}   # norm_name → [durations]
    raw_display_name = {}   # norm_name → raw name for display

    for issue in sprint_issues:
        for state in issue.get("states", []):
            raw  = state.get("state", "")
            norm = normalise_state(raw)
            if is_terminal(raw):
                continue
            entered = parse_date(state.get("entered"))
            exited  = parse_date(state.get("exited"))
            if entered and exited:
                dur = (exited - entered).days + (exited - entered).seconds / 86400
                stage_durations.setdefault(norm, []).append(dur)
                raw_display_name[norm] = raw

    # Passive states are never bottlenecks — tickets wait in these normally
    PASSIVE_STATES = {"todo", "deployment"}

    stage_analysis = []
    for norm_stage, durations in stage_durations.items():
        if not durations:
            continue
        median_dur       = float(np.median(durations))
        default_med      = DEFAULT_MEDIANS.get(norm_stage, 2.0)
        delay_vs_default = round(median_dur - default_med, 2)
        flagged_count    = sum(1 for d in durations if d > default_med * 1.5)
        is_passive       = norm_stage in PASSIVE_STATES

        stage_analysis.append({
            "stage":           raw_display_name.get(norm_stage, norm_stage),
            "norm_stage":      norm_stage,
            "avg_days":        round(float(np.mean(durations)), 2),
            "median_days":     round(median_dur, 2),
            "max_days":        round(max(durations), 2),
            "issues_through":  len(durations),
            "flagged_count":   flagged_count,
            "delay_vs_median": delay_vs_default,
            # Passive states (todo/backlog) are never bottlenecks
            "is_bottleneck":   delay_vs_default > 0.5 and not is_passive,
        })

    stage_analysis.sort(key=lambda x: x["delay_vs_median"], reverse=True)

    # Compute sprint-local medians for hygiene thresholds
    local_medians = {}
    for norm_stage, durations in stage_durations.items():
        if durations:
            local_medians[norm_stage] = float(np.median(durations))

    # ── 4. HYGIENE SCORE ──────────────────────────────────────────────────────
    # FIX 2: only check ACTIVE work states, not passive states like backlog/todo
    # Use sprint-local medians so thresholds reflect this team's actual pace
    hygiene_issues = []
    hygiene_score  = 100
    seen_issues    = set()  # cap one hygiene flag per issue to avoid over-penalising

    for issue in sprint_issues:
        issue_id     = issue.get("issue_id")
        issue_flagged = False

        for state in issue.get("states", []):
            raw  = state.get("state", "")
            norm = normalise_state(raw)

            # Only hygiene-check active work states
            if norm not in ACTIVE_WORK_STATES:
                continue
            if is_terminal(raw):
                continue

            entered = parse_date(state.get("entered"))
            exited  = parse_date(state.get("exited"))

            # Still open active state — ticket not being tracked
            if entered and not exited:
                if issue_id not in seen_issues:
                    hygiene_issues.append({
                        "issue_id": issue_id,
                        "title":    issue.get("summary", issue.get("title", "")),
                        "state":    raw,
                        "issue":    f"Still in {raw} with no exit — state may not be updated",
                        "assignee": issue.get("assignee"),
                    })
                    hygiene_score -= 5
                    seen_issues.add(issue_id)
                continue

            if entered and exited:
                dur         = (exited - entered).days
                # Use local median if available, else default
                local_med   = local_medians.get(norm, DEFAULT_MEDIANS.get(norm, 2.0))
                default_med = DEFAULT_MEDIANS.get(norm, 2.0)

                # Suspiciously round duration (weekly batch update)
                if dur > local_med * 2 and dur % 7 == 0 and not issue_flagged:
                    hygiene_issues.append({
                        "issue_id": issue_id,
                        "title":    issue.get("summary", issue.get("title", "")),
                        "state":    raw,
                        "issue":    f"Duration {dur}d is a round number — possibly batch-updated",
                        "assignee": issue.get("assignee"),
                    })
                    hygiene_score -= 3
                    issue_flagged = True

                # Very long active state — more than 3x the local median
                elif dur > local_med * 3 and not issue_flagged:
                    hygiene_issues.append({
                        "issue_id": issue_id,
                        "title":    issue.get("summary", issue.get("title", "")),
                        "state":    raw,
                        "issue":    f"Spent {dur}d in {raw} vs team median {round(local_med,1)}d",
                        "assignee": issue.get("assignee"),
                    })
                    hygiene_score -= 4
                    issue_flagged = True

    # Ratio-based score: % of issues without hygiene problems
    # More meaningful than penalty-based for real datasets
    unique_flagged = len(set(h["issue_id"] for h in hygiene_issues))
    hygiene_score  = round((total_committed - unique_flagged) / total_committed * 100)                      if total_committed else 100
    hygiene_score  = max(0, min(100, hygiene_score))
    hygiene_grade  = (
        "Excellent" if hygiene_score >= 90 else
        "Good"      if hygiene_score >= 75 else
        "Fair"      if hygiene_score >= 60 else
        "Poor"
    )

    # ── 5. MISSED ITEMS ───────────────────────────────────────────────────────
    missed = []
    for issue in sprint_issues:
        if issue.get("committed") and not issue.get("delivered"):
            states     = issue.get("states", [])
            last_state = states[-1].get("state") if states else "unknown"
            missed.append({
                "issue_id":     issue.get("issue_id"),
                "title":        issue.get("summary", issue.get("title", "")),
                "type":         issue.get("type"),
                "assignee":     issue.get("assignee"),
                "story_points": issue.get("story_points"),
                "stuck_at":     last_state,
            })

    # ── 6. ROOT CAUSE PER FLAGGED ISSUE ──────────────────────────────────────
    # FIX 3: uses normalised state name for threshold lookup
    flagged_with_causes = []
    if reasoning_artifact:
        from reasoning_engine import derive_features, classify_root_cause

        simple_baselines = {}
        for norm_stage in stage_durations:
            for itype in ["story", "bug", "task", "initiative", "epic"]:
                key = f"{itype}::{norm_stage}"
                simple_baselines[key] = {
                    "median": DEFAULT_MEDIANS.get(norm_stage, 2.0),
                    "p75":    DEFAULT_MEDIANS.get(norm_stage, 2.0) * 1.5,
                    "p90":    DEFAULT_MEDIANS.get(norm_stage, 2.0) * 2.5,
                }

        for issue in sprint_issues:
            for state in issue.get("states", []):
                raw  = state.get("state", "")
                norm = normalise_state(raw)
                if is_terminal(raw):
                    continue
                # Skip passive states for root cause analysis
                if norm in PASSIVE_STATES:
                    continue
                entered = parse_date(state.get("entered"))
                exited  = parse_date(state.get("exited"))
                if not entered or not exited:
                    continue
                dur     = (exited - entered).days
                default = DEFAULT_MEDIANS.get(norm, 2.0)
                if dur > default * 1.5:
                    features = derive_features(
                        flagged_issue=issue,
                        flagged_state=raw,    # pass raw name so derive_features can find it
                        all_issues=sprint_issues,
                        baselines=simple_baselines,
                    )
                    result = classify_root_cause(features, reasoning_artifact)
                    flagged_with_causes.append({
                        "issue_id":        issue.get("issue_id"),
                        "title":           issue.get("summary", issue.get("title", "")),
                        "assignee":        issue.get("assignee"),
                        "state":           raw,
                        "norm_state":      norm,
                        "duration":        round(dur, 1),
                        "expected":        round(default, 1),
                        "over_by":         round(dur - default, 1),
                        "root_cause":      result["root_cause"],
                        "confidence":      result["confidence"],
                        "confidence_score": result.get("confidence_score", 0),
                    })

    flagged_with_causes.sort(key=lambda x: x["over_by"], reverse=True)

    root_cause_summary = {}
    for f in flagged_with_causes:
        rc = f["root_cause"]
        root_cause_summary[rc] = root_cause_summary.get(rc, 0) + 1

    # ── 7. RECOMMENDATIONS ────────────────────────────────────────────────────
    recommendations = []
    top_b = stage_analysis[0] if stage_analysis else None
    if top_b and top_b["is_bottleneck"]:
        recommendations.append(
            f"{top_b['stage'].replace('_',' ').title()} was the primary bottleneck "
            f"({top_b['median_days']}d median vs {DEFAULT_MEDIANS.get(top_b['norm_stage'], 2.0)}d expected). "
            f"Review capacity before next sprint."
        )
    if scope_creep_issues:
        undelivered = sum(1 for i in scope_creep_issues if not i["delivered"])
        recommendations.append(
            f"{len(scope_creep_issues)} tickets added after sprint start "
            f"({undelivered} not delivered). Lock sprint scope at kickoff."
        )
    if hygiene_score < 75:
        recommendations.append(
            f"Hygiene score {hygiene_score}/100. "
            f"{len(hygiene_issues)} active-state tickets have update issues. "
            f"Encourage daily ticket updates."
        )
    top_rc = Counter(f["root_cause"] for f in flagged_with_causes).most_common(1)
    if top_rc:
        rc, count = top_rc[0]
        recommendations.append(
            f"Most common delay cause: {rc.replace('_',' ')} ({count} issues). "
            + ("Review team workload." if rc == "assignee_overloaded" else
               "Check stage handoffs." if rc == "late_handoff" else
               "Audit blockers pre-sprint." if rc == "dependency_delay" else
               "Enforce daily updates." if rc == "hygiene_issue" else
               "Lock sprint scope.")
        )
    if delivery_rate < 70:
        recommendations.append(
            f"Delivery rate {delivery_rate}% below 70% target. "
            f"Reduce committed scope by 15-20% next sprint."
        )

    # ── 8. LLM DEEP ANALYSIS ──────────────────────────────────────────────────
    llm_analysis = {}
    try:
        from llm_analysis_layer import analyse_sprint_with_llm
        sprint_data_for_llm = {
            "sprint_id":           sprint_id,
            "sprint_start":        sprint_start,
            "sprint_end":          sprint_end,
            "total_committed":     total_committed,
            "total_delivered":     total_delivered,
            "delivery_rate_pct":   delivery_rate,
            "stage_analysis":      stage_analysis,
            "scope_creep_issues":  scope_creep_issues,
            "hygiene_score":       hygiene_score,
            "missed_items":        missed,
            "flagged_with_causes": flagged_with_causes[:15],
            "root_cause_summary":  root_cause_summary,
            "hygiene_issues":      hygiene_issues,
        }
        print(f"  Running LLM analysis...")
        llm_analysis = analyse_sprint_with_llm(sprint_data_for_llm)
        print(f"  LLM analysis complete (source: {llm_analysis.get('source','unknown')})")
    except ImportError:
        print("  llm_analysis_layer not found — skipping LLM analysis")
    except Exception as e:
        print(f"  LLM analysis failed: {e}")

    return {
        "sprint_id":           sprint_id,
        "sprint_start":        sprint_start,
        "sprint_end":          sprint_end,
        "total_committed":     total_committed,
        "total_delivered":     total_delivered,
        "delivery_rate_pct":   delivery_rate,
        "sp_committed":        sp_committed,
        "sp_delivered":        sp_delivered,
        "by_type":             by_type,
        "stage_analysis":      stage_analysis,
        "scope_creep_issues":  scope_creep_issues,
        "hygiene_score":       hygiene_score,
        "hygiene_grade":       hygiene_grade,
        "hygiene_issues":      hygiene_issues[:10],
        "missed_items":        missed,
        "flagged_with_causes": flagged_with_causes[:15],
        "root_cause_summary":  root_cause_summary,
        "recommendations":     recommendations,
        "llm_analysis":        llm_analysis,
    }


# ── MAIN ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sprint", nargs="+", default=["sprint_03"])
    parser.add_argument("--data",   default="data/sprint_data.json")
    args = parser.parse_args()

    with open(args.data) as f:
        issues = json.load(f)

    try:
        with open("data/reasoning_engine.pkl", "rb") as f:
            reasoning = pickle.load(f)
        print("Reasoning engine loaded")
    except:
        reasoning = None
        print("No reasoning engine — running without root cause analysis")

    results = []
    for sprint_id in args.sprint:
        print(f"\nAnalysing {sprint_id}...")
        result = analyse_single_sprint(issues, sprint_id, reasoning)
        results.append(result)

        print(f"  Delivery rate  : {result['delivery_rate_pct']}%")
        print(f"  Hygiene score  : {result['hygiene_score']}/100 ({result['hygiene_grade']})")
        print(f"  Scope creep    : {len(result['scope_creep_issues'])} tickets added late")
        if result["stage_analysis"]:
            top = result["stage_analysis"][0]
            print(f"  Top bottleneck : {top['stage']} ({top['median_days']}d)")
        if result["flagged_with_causes"]:
            top = Counter(f["root_cause"] for f in result["flagged_with_causes"]).most_common(1)[0]
            print(f"  Top root cause : {top[0]} ({top[1]} issues)")
        print(f"  Root cause summary: {result['root_cause_summary']}")

    with open("data/single_sprint_data.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSaved to data/single_sprint_data.json")

    result = subprocess.run(["node", "single_sprint_report.js"],
                             capture_output=True, text=True)
    if result.returncode != 0:
        print(f"Report error: {result.stderr}")
    else:
        print(result.stdout.strip())
