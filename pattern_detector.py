"""
pattern_detector.py
--------------------
Looks across all sprint results to find recurring patterns.

Key change from v1:
  Systemic/recurring/isolated classification is now model-driven,
  not a hardcoded threshold. The severity_classifier uses 8 features
  per bottleneck instead of a single frequency_pct >= 50 check.
"""

from collections import Counter
import pickle
import numpy as np
import pandas as pd


def detect_patterns(sprint_results: list, df: pd.DataFrame,
                    severity_artifact=None) -> dict:
    """
    Looks across all sprint results to find recurring patterns.
    Returns ranked systemic issues, assignee patterns, and trend data.
    """
    total_sprints = len(sprint_results)

    # Load severity classifier if not passed in
    if severity_artifact is None:
        try:
            with open("data/severity_classifier.pkl", "rb") as f:
                severity_artifact = pickle.load(f)
        except FileNotFoundError:
            severity_artifact = None

    # ── Bottleneck frequency across sprints ───────────────────────────────────
    state_sprint_count = Counter()
    for result in sprint_results:
        for b in result.get("bottlenecks", []):
            state_sprint_count[b["state"]] += 1

    systemic_bottlenecks = []
    for state, count in state_sprint_count.most_common():
        pct = round(count / total_sprints * 100, 1)

        # ── Model-based severity classification ───────────────────────────────
        if severity_artifact:
            from severity_classifier import (
                extract_bottleneck_features, classify_severity
            )
            features = extract_bottleneck_features(state, sprint_results, total_sprints)
            result   = classify_severity(features, severity_artifact)
            severity   = result["severity"]
            sev_conf   = result["confidence"]
        else:
            # Fallback to simple threshold only if model not available
            severity = "systemic" if pct >= 50 else "recurring"
            sev_conf = None

        systemic_bottlenecks.append({
            "state":              state,
            "sprints_affected":   count,
            "out_of":             total_sprints,
            "frequency_pct":      pct,
            "severity":           severity,
            "severity_confidence": sev_conf,
        })

    # ── Assignee patterns ─────────────────────────────────────────────────────
    assignee_flags        = Counter()
    assignee_sprint_flags = {}

    for result in sprint_results:
        sprint_id = result["sprint_id"]
        for issue in result.get("flagged_issues", []):
            assignee = issue["assignee"]
            assignee_flags[assignee] += 1
            if assignee not in assignee_sprint_flags:
                assignee_sprint_flags[assignee] = set()
            assignee_sprint_flags[assignee].add(sprint_id)

    assignee_patterns = []
    for assignee, total_flags in assignee_flags.most_common():
        sprints_flagged = len(assignee_sprint_flags[assignee])
        flags_per_sprint = round(total_flags / sprints_flagged, 1) if sprints_flagged else 0

        # Model-based note using same signals
        if severity_artifact:
            # Build simple feature dict for assignee
            freq_pct = sprints_flagged / total_sprints * 100
            asgn_features = {
                "frequency_pct":           freq_pct,
                "avg_issues_per_sprint":   flags_per_sprint,
                "is_trending_worse":       0,
                "consecutive_sprints":     min(sprints_flagged, total_sprints),
                "severity_critical_ratio": 0.3,
                "miss_rate_correlation":   0.4,
                "sprints_in_second_half":  sprints_flagged / max(total_sprints // 2, 1),
                "total_flags":             min(total_flags, 50),
            }
            from severity_classifier import classify_severity
            asgn_result = classify_severity(asgn_features, severity_artifact)
            note = (
                "Consistent delays — review workload" if asgn_result["severity"] == "systemic" else
                "Recurring delays — monitor closely"  if asgn_result["severity"] == "recurring" else
                "Occasional delays"
            )
        else:
            note = "Consistent delays — review workload" \
                   if sprints_flagged >= total_sprints * 0.4 else "Occasional delays"

        assignee_patterns.append({
            "assignee":        assignee,
            "total_flags":     total_flags,
            "sprints_flagged": sprints_flagged,
            "flags_per_sprint": flags_per_sprint,
            "out_of":          total_sprints,
            "note":            note,
        })

    # ── Delivery rate trend ───────────────────────────────────────────────────
    delivery_rates = [
        {"sprint_id": r["sprint_id"], "rate": r["delivery_rate_pct"]}
        for r in sprint_results
    ]
    rates           = [r["rate"] for r in delivery_rates]
    avg_rate        = round(sum(rates) / len(rates), 1)
    half            = len(rates) // 2
    first_half_avg  = round(sum(rates[:half]) / half, 1)
    second_half_avg = round(sum(rates[half:]) / (len(rates) - half), 1)
    trend = ("improving" if second_half_avg > first_half_avg else
             "declining" if second_half_avg < first_half_avg else "stable")

    # ── Miss rate by issue type ───────────────────────────────────────────────
    issues = df.drop_duplicates(subset="issue_id")
    miss_by_type = {}
    for issue_type, group in issues.groupby("type"):
        committed = group[group["committed"]]
        missed    = committed[~committed["delivered"]]
        miss_rate = round(len(missed) / len(committed) * 100, 1) if len(committed) else 0
        miss_by_type[issue_type] = {
            "committed":     len(committed),
            "missed":        len(missed),
            "miss_rate_pct": miss_rate,
        }

    return {
        "total_sprints":        total_sprints,
        "avg_delivery_rate":    avg_rate,
        "delivery_trend":       trend,
        "first_half_avg_rate":  first_half_avg,
        "second_half_avg_rate": second_half_avg,
        "systemic_bottlenecks": systemic_bottlenecks,
        "assignee_patterns":    assignee_patterns,
        "miss_rate_by_type":    miss_by_type,
        "delivery_rates":       delivery_rates,
    }


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from data_loader import load_sprint_data
    from baseline_engine import compute_baselines
    from analysis_engine import analyse_all_sprints, load_reasoning_engine

    df        = load_sprint_data("data/sprint_data.json")
    baselines = compute_baselines(df)
    reasoning = load_reasoning_engine()
    results   = analyse_all_sprints(df, baselines, reasoning_artifact=reasoning)
    patterns  = detect_patterns(results, df)

    print("\n── Bottlenecks (model-classified) ───────────────────────────────")
    print(f"{'State':<16} {'Sprints':<10} {'Freq':<8} {'OLD':<12} {'NEW (model)':<12} {'Conf'}")
    print("-" * 72)
    for b in patterns["systemic_bottlenecks"]:
        old = "systemic" if b["frequency_pct"] >= 50 else "recurring"
        diff = " ← CHANGED" if old != b["severity"] else ""
        print(f"  {b['state']:<14} {b['sprints_affected']}/{b['out_of']:<7} "
              f"{b['frequency_pct']:<8} {old:<12} {b['severity']:<12} "
              f"{(b['severity_confidence'] or 0)*100:.0f}%{diff}")

    print("\n── Assignee Patterns (model-classified) ────────────────────────")
    for a in patterns["assignee_patterns"]:
        print(f"  {a['assignee']:<8} {a['sprints_flagged']}/{a['out_of']} sprints  "
              f"{a['total_flags']} flags  {a['note']}")
