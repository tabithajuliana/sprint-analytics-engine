"""
run_all.py
----------
Orchestrates the full Sprint Analytics pipeline for all three datasets.

Pipeline per dataset:
  1. Load field classifier + reasoning engine (once, reused for all datasets)
  2. Load and normalise sprint data
  3. Compute baselines
  4. Analyse all sprints (with root cause classification per flagged issue)
  5. Detect patterns
  6. Generate Word report
"""

import json
import subprocess
from data_loader import load_sprint_data, get_sprint_summary
from baseline_engine import compute_baselines, save_baselines
from analysis_engine import analyse_all_sprints, load_reasoning_engine
from pattern_detector import detect_patterns


def run_pipeline(data_path, team_name, date_range, dataset_name,
                 reasoning_artifact=None):
    print(f"\n{'='*60}")
    print(f"  {team_name}")
    print(f"{'='*60}")

    # Step 1 — Load data
    df = load_sprint_data(data_path)

    # Step 2 — Compute baselines
    baselines = compute_baselines(df)
    save_baselines(baselines, f"data/baselines_{dataset_name}.json")
    avg = baselines["__sprint_averages__"]
    print(f"  Avg delivery rate : {avg['avg_delivery_rate_pct']}%")

    # Step 3 — Analyse sprints (with root cause if reasoning engine loaded)
    print(f"\n  Analysing sprints...")
    sprint_results = analyse_all_sprints(
        df, baselines,
        reasoning_artifact=reasoning_artifact,
    )

    # Step 4 — Detect patterns
    print(f"\n  Detecting patterns...")
    patterns = detect_patterns(sprint_results, df)
    print(f"  Delivery trend    : {patterns['delivery_trend']}")

    # Step 5 — Aggregate root cause summary across all sprints
    all_root_causes = {}
    for result in sprint_results:
        for cause, count in result.get("root_cause_summary", {}).items():
            all_root_causes[cause] = all_root_causes.get(cause, 0) + count

    if all_root_causes:
        print(f"\n  Root cause summary across all sprints:")
        for cause, count in sorted(all_root_causes.items(),
                                    key=lambda x: x[1], reverse=True):
            print(f"    {cause:<25} {count} flagged issues")

    # Step 6 — Generate report
    print(f"\n  Generating report...")
    report_data = {
        "team_name":        team_name,
        "date_range":       date_range,
        "dataset_name":     dataset_name,
        "patterns":         patterns,
        "sprint_results":   sprint_results,
        "root_cause_summary": all_root_causes,
    }
    with open("data/report_data.json", "w") as f:
        json.dump(report_data, f, indent=2)

    result = subprocess.run(
        ["node", "report_generator.js"],
        capture_output=True, text=True
    )
    if result.returncode != 0:
        print(f"  Report error: {result.stderr}")
    else:
        print(f"  {result.stdout.strip()}")


if __name__ == "__main__":

    # Load reasoning engine once — reused across all datasets
    print("Loading reasoning engine...")
    reasoning = load_reasoning_engine("data/reasoning_engine.pkl")
    if reasoning:
        print("  Reasoning engine ready")
    else:
        print("  Reasoning engine not found — running without root cause analysis")
        print("  Run: python3 reasoning_engine.py  to train it first")

    # Run all three datasets
    run_pipeline(
        data_path         = "data/sprint_data.json",
        team_name         = "Engineering Team A  —  Average Performance",
        date_range        = "January 2024 – March 2024",
        dataset_name      = "team_a",
        reasoning_artifact= reasoning,
    )

    run_pipeline(
        data_path         = "data/team_b_high_performing.json",
        team_name         = "Engineering Team B  —  High Performing",
        date_range        = "January 2024 – March 2024",
        dataset_name      = "team_b_high_performing",
        reasoning_artifact= reasoning,
    )

    run_pipeline(
        data_path         = "data/team_c_struggling.json",
        team_name         = "Engineering Team C  —  Needs Improvement",
        date_range        = "January 2024 – March 2024",
        dataset_name      = "team_c_struggling",
        reasoning_artifact= reasoning,
    )

    print(f"\n{'='*60}")
    print(f"  All 3 reports generated.")
    print(f"  data/retrospective_team_a.docx")
    print(f"  data/retrospective_team_b_high_performing.docx")
    print(f"  data/retrospective_team_c_struggling.docx")
    print(f"{'='*60}\n")
