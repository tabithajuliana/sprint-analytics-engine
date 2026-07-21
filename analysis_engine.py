"""
analysis_engine.py
------------------
Analyses sprint data against baselines, flags issues exceeding thresholds.

Now includes reasoning engine integration:
  - Every flagged issue gets a root_cause classification
  - derive_features() extracts 12 structured inputs per flagged issue
  - classify_root_cause() outputs why the delay happened
"""

import pickle
import pandas as pd
from baseline_engine import get_threshold


# ── LOAD REASONING ENGINE ─────────────────────────────────────────────────────

def load_reasoning_engine(model_path="data/reasoning_engine.pkl"):
    try:
        with open(model_path, "rb") as f:
            return pickle.load(f)
    except FileNotFoundError:
        print(f"Reasoning engine not found at {model_path}")
        print("Run reasoning_engine.py first to train and save the model.")
        return None


# ── MAIN ANALYSIS ─────────────────────────────────────────────────────────────

def analyse_sprint(
    df: pd.DataFrame,
    sprint_id: str,
    baselines: dict,
    reasoning_artifact=None,
    all_issues_raw: list = None,
) -> dict:
    """
    Analyses a single sprint against baselines.
    If reasoning_artifact is provided, adds root cause to each flagged issue.
    """
    sprint_df = df[df["sprint_id"] == sprint_id].copy()
    if sprint_df.empty:
        return {"error": f"Sprint {sprint_id} not found"}

    issues          = sprint_df.drop_duplicates(subset="issue_id")
    total_committed = len(issues[issues["committed"]])
    total_delivered = len(issues[issues["delivered"]])
    delivery_rate   = round(total_delivered / total_committed * 100, 1) \
                      if total_committed else 0

    sp_committed = issues[issues["committed"]]["story_points"].sum()
    sp_delivered = issues[issues["delivered"]]["story_points"].sum()

    # ── Flag issues exceeding thresholds ─────────────────────────────────────
    flagged_issues     = []
    state_delay_counts = {}

    for _, row in sprint_df.iterrows():
        if row["duration_days"] is None or pd.isna(row["duration_days"]):
            continue

        threshold = get_threshold(baselines, row["type"], row["state"])
        if not threshold:
            continue

        severity = None
        if row["duration_days"] > threshold["p90"]:
            severity = "critical"
        elif row["duration_days"] > threshold["p75"]:
            severity = "warning"

        if severity:
            flag = {
                "issue_id":      row["issue_id"],
                "title":         row["title"],
                "type":          row["type"],
                "assignee":      row["assignee"],
                "state":         row["state"],
                "duration_days": row["duration_days"],
                "expected_days": threshold["median"],
                "p75":           threshold["p75"],
                "p90":           threshold["p90"],
                "severity":      severity,
                "root_cause":    None,
                "root_cause_confidence": None,
            }

            # ── Add root cause if reasoning engine is available ───────────────
            if reasoning_artifact:
                root_cause_result = _classify_root_cause(
                    row, sprint_df, baselines, reasoning_artifact
                )
                if root_cause_result:
                    flag["root_cause"]            = root_cause_result["root_cause"]
                    flag["root_cause_confidence"] = root_cause_result["confidence"]

            flagged_issues.append(flag)
            state_delay_counts[row["state"]] = \
                state_delay_counts.get(row["state"], 0) + 1

    # ── Missed items ──────────────────────────────────────────────────────────
    missed = []
    for _, issue in issues[issues["committed"] & ~issues["delivered"]].iterrows():
        issue_states = sprint_df[sprint_df["issue_id"] == issue["issue_id"]]
        last_state   = issue_states.iloc[-1]["state"] \
                       if not issue_states.empty else "unknown"
        missed.append({
            "issue_id":     issue["issue_id"],
            "title":        issue["title"],
            "type":         issue["type"],
            "assignee":     issue["assignee"],
            "story_points": issue["story_points"],
            "stuck_at":     last_state,
        })

    # ── Bottlenecks ───────────────────────────────────────────────────────────
    bottlenecks = sorted(
        [{"state": s, "issues_affected": c}
         for s, c in state_delay_counts.items()],
        key=lambda x: x["issues_affected"],
        reverse=True,
    )

    # ── Root cause summary ────────────────────────────────────────────────────
    root_cause_summary = {}
    if reasoning_artifact:
        for flag in flagged_issues:
            rc = flag.get("root_cause")
            if rc:
                root_cause_summary[rc] = root_cause_summary.get(rc, 0) + 1

    return {
        "sprint_id":              sprint_id,
        "total_committed":        total_committed,
        "total_delivered":        total_delivered,
        "delivery_rate_pct":      delivery_rate,
        "story_points_committed": int(sp_committed),
        "story_points_delivered": int(sp_delivered),
        "flagged_issues":         flagged_issues,
        "bottlenecks":            bottlenecks,
        "missed_items":           missed,
        "root_cause_summary":     root_cause_summary,
    }


def analyse_all_sprints(
    df: pd.DataFrame,
    baselines: dict,
    reasoning_artifact=None,
) -> list:
    """Runs analysis on every sprint."""
    sprint_ids = sorted(df["sprint_id"].unique())
    results    = []
    for sprint_id in sprint_ids:
        result = analyse_sprint(
            df, sprint_id, baselines,
            reasoning_artifact=reasoning_artifact,
        )
        results.append(result)
        flagged = len(result.get("flagged_issues", []))
        rc_summary = result.get("root_cause_summary", {})
        rc_str = ""
        if rc_summary:
            top_rc = max(rc_summary, key=rc_summary.get)
            rc_str = f"  top cause: {top_rc} ({rc_summary[top_rc]})"
        print(f"  {sprint_id}: {result['delivery_rate_pct']}% delivery, "
              f"{flagged} flags{rc_str}")
    return results


# ── ROOT CAUSE HELPER ─────────────────────────────────────────────────────────

def _classify_root_cause(row, sprint_df, baselines, reasoning_artifact):
    """
    Derives features for a flagged issue and classifies root cause.
    Uses the reasoning_engine module internally.
    """
    try:
        from reasoning_engine import derive_features, classify_root_cause

        # Build issue dict in the format derive_features expects
        issue_dict = {
            "issue_id":     row["issue_id"],
            "type":         row["type"],
            "story_points": row["story_points"],
            "assignee":     row["assignee"],
            "sprint_start": row["sprint_start"],
            "sprint_end":   row["sprint_end"],
            "states": [
                {
                    "state":   r["state"],
                    "entered": r["entered"],
                    "exited":  r["exited"],
                }
                for _, r in sprint_df[
                    sprint_df["issue_id"] == row["issue_id"]
                ].iterrows()
            ]
        }

        # Build all_issues list for assignee concurrency check
        all_issues = []
        for issue_id in sprint_df["issue_id"].unique():
            issue_rows = sprint_df[sprint_df["issue_id"] == issue_id]
            first = issue_rows.iloc[0]
            all_issues.append({
                "issue_id": issue_id,
                "assignee": first["assignee"],
                "states": [
                    {"state": r["state"], "entered": r["entered"], "exited": r["exited"]}
                    for _, r in issue_rows.iterrows()
                ]
            })

        features = derive_features(
            flagged_issue=issue_dict,
            flagged_state=row["state"],
            all_issues=all_issues,
            baselines=baselines,
            comments=[],
        )

        return classify_root_cause(features, reasoning_artifact)

    except Exception as e:
        return None


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from data_loader import load_sprint_data
    from baseline_engine import compute_baselines

    df        = load_sprint_data("data/sprint_data.json")
    baselines = compute_baselines(df)

    # Load reasoning engine
    reasoning = load_reasoning_engine()

    print("\nAnalysing all sprints with root cause classification...")
    results = analyse_all_sprints(df, baselines, reasoning_artifact=reasoning)

    # Show sprint_03 with root causes
    s = next(r for r in results if r["sprint_id"] == "sprint_03")
    print(f"\nSprint 03 — Root Cause Summary:")
    for cause, count in sorted(s["root_cause_summary"].items(),
                                key=lambda x: x[1], reverse=True):
        print(f"  {cause:<25} {count} issues")

    print(f"\nSample flagged issues with root causes:")
    for flag in s["flagged_issues"][:5]:
        print(f"  {flag['issue_id']} | {flag['state']:<14} | "
              f"{flag['severity']:<8} | "
              f"{flag.get('root_cause', 'n/a'):<25} | "
              f"{(flag.get('root_cause_confidence') or 0)*100:.0f}%")
