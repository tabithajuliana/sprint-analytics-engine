import json
import pandas as pd
from data_loader import load_sprint_data, get_sprint_summary


STATES_TO_ANALYSE = ["todo", "in_progress", "code_review", "qa", "deployment"]


def compute_baselines(df: pd.DataFrame) -> dict:
    """
    Computes performance baselines from historical sprint data.
    Groups by issue type + state and computes statistical thresholds.
    Returns a dict with per-group thresholds and sprint-level averages.
    """
    # Only use completed state durations (not open/null)
    completed = df[
        (df["duration_days"].notna()) &
        (df["state"].isin(STATES_TO_ANALYSE))
    ].copy()

    baselines = {}

    # ── Per issue type + state thresholds ────────────────────────────────────
    for (issue_type, state), group in completed.groupby(["type", "state"]):
        key = f"{issue_type}::{state}"
        baselines[key] = {
            "issue_type": issue_type,
            "state":      state,
            "count":      len(group),
            "mean":       round(group["duration_days"].mean(), 2),
            "median":     round(group["duration_days"].median(), 2),
            "std":        round(group["duration_days"].std(), 2),
            "p75":        round(group["duration_days"].quantile(0.75), 2),
            "p90":        round(group["duration_days"].quantile(0.90), 2),
        }

    # ── Sprint level averages ─────────────────────────────────────────────────
    summary = get_sprint_summary(df)
    baselines["__sprint_averages__"] = {
        "avg_delivery_rate_pct":          round(summary["delivery_rate_pct"].mean(), 1),
        "avg_items_per_sprint":           round(summary["total_committed"].mean(), 1),
        "avg_story_points_per_sprint":    round(summary["total_story_points_committed"].mean(), 1),
    }

    return baselines


def save_baselines(baselines: dict, path: str = "data/baselines.json"):
    with open(path, "w") as f:
        json.dump(baselines, f, indent=2)
    print(f"Baselines saved to {path}")


def load_baselines(path: str = "data/baselines.json") -> dict:
    with open(path, "r") as f:
        return json.load(f)


def get_threshold(baselines: dict, issue_type: str, state: str) -> dict:
    """Returns thresholds for a specific issue type + state combination."""
    key = f"{issue_type}::{state}"
    return baselines.get(key, None)


def print_baselines(baselines: dict):
    print("\n── Baselines by Issue Type and State ──────────────────────────────")
    print(f"{'Type':<8} {'State':<14} {'Count':<7} {'Mean':>6} {'Median':>8} {'p75 warn':>10} {'p90 crit':>10}")
    print("-" * 68)
    for key, val in baselines.items():
        if key == "__sprint_averages__":
            continue
        print(
            f"{val['issue_type']:<8} {val['state']:<14} {val['count']:<7} "
            f"{val['mean']:>6.2f} {val['median']:>8.2f} "
            f"{val['p75']:>10.2f} {val['p90']:>10.2f}"
        )
    avg = baselines["__sprint_averages__"]
    print(f"\nSprint averages:")
    print(f"  Avg delivery rate : {avg['avg_delivery_rate_pct']}%")
    print(f"  Avg items/sprint  : {avg['avg_items_per_sprint']}")
    print(f"  Avg story points  : {avg['avg_story_points_per_sprint']}")


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df = load_sprint_data("data/sprint_data.json")
    baselines = compute_baselines(df)
    save_baselines(baselines)
    print_baselines(baselines)
