"""
data_loader.py
--------------
Loads sprint JSON data, validates records, computes state durations,
and returns a flat DataFrame.

Now includes optional field classification:
  - load_sprint_data()         : standard load (field names already known)
  - load_unknown_schema()      : for arbitrary Jira exports with custom field names
                                 uses field_classifier_v2 to auto-map fields
"""

import json
import pickle
import pandas as pd
from datetime import datetime


# ── STANDARD LOADER ───────────────────────────────────────────────────────────

def load_sprint_data(filepath: str) -> pd.DataFrame:
    """
    Loads sprint JSON data with known standard field names.
    Validates records, computes state durations, returns flat DataFrame.
    """
    with open(filepath, "r") as f:
        raw = json.load(f)

    print(f"Loaded {len(raw)} issues from {filepath}")

    rows    = []
    skipped = 0

    for issue in raw:
        required = ["issue_id", "type", "story_points", "assignee",
                    "sprint_id", "sprint_start", "sprint_end",
                    "committed", "delivered", "states"]
        if not all(k in issue for k in required):
            skipped += 1
            continue

        for state in issue["states"]:
            entered = _parse_date(state.get("entered"))
            exited  = _parse_date(state.get("exited"))

            if entered and exited:
                duration_days = (exited - entered).days + \
                                (exited - entered).seconds / 86400
            else:
                duration_days = None

            rows.append({
                "issue_id":      issue["issue_id"],
                "title":         issue.get("title", ""),
                "type":          issue["type"],
                "story_points":  issue["story_points"],
                "assignee":      issue["assignee"],
                "sprint_id":     issue["sprint_id"],
                "sprint_start":  issue["sprint_start"],
                "sprint_end":    issue["sprint_end"],
                "committed":     issue["committed"],
                "delivered":     issue["delivered"],
                "state":         state["state"],
                "entered":       state.get("entered"),
                "exited":        state.get("exited"),
                "duration_days": round(duration_days, 2) if duration_days else None,
            })

    df = pd.DataFrame(rows)

    if skipped:
        print(f"Skipped {skipped} invalid records")

    print(f"DataFrame ready: {len(df)} rows, {df['issue_id'].nunique()} unique issues")
    return df


# ── UNKNOWN SCHEMA LOADER ─────────────────────────────────────────────────────

def load_unknown_schema(
    filepath: str,
    classifier_path: str = "data/field_classifier_v2.pkl",
    confidence_threshold: float = 0.4,
) -> pd.DataFrame:
    """
    Loads a Jira export with arbitrary/custom field names.
    Uses field_classifier_v2 to auto-map fields to standard names.

    This is the platform-agnostic entry point — works with any
    Jira, ClickUp, or Asana export regardless of how fields are named.
    """
    # Load field classifier
    try:
        with open(classifier_path, "rb") as f:
            classifier_artifact = pickle.load(f)
        print(f"Field classifier loaded from {classifier_path}")
    except FileNotFoundError:
        print(f"Field classifier not found at {classifier_path}")
        print("Run field_classifier_v2.py first to train and save the model.")
        return pd.DataFrame()

    with open(filepath, "r") as f:
        raw = json.load(f)

    print(f"Loaded {len(raw)} issues from {filepath}")
    print("Auto-mapping field names using field classifier...")

    # ── Step 1: Collect sample values per field across all issues ─────────────
    field_samples = {}
    for issue in raw[:20]:  # sample first 20 issues
        for key, value in issue.items():
            if key == "states":
                continue
            if key not in field_samples:
                field_samples[key] = []
            if len(field_samples[key]) < 8:
                field_samples[key].append(value)

    # Also collect state field samples
    for issue in raw[:20]:
        for state in issue.get("states", [])[:3]:
            for key, value in state.items():
                full_key = f"state__{key}"
                if full_key not in field_samples:
                    field_samples[full_key] = []
                if len(field_samples[full_key]) < 8:
                    field_samples[full_key].append(value)

    # ── Step 2: Classify each field ───────────────────────────────────────────
    from field_classifier_v2 import classify as classify_field

    field_mapping = {}   # raw_field_name → semantic_field_name
    print(f"\n{'Raw Field':<28} {'Mapped To':<22} {'Confidence':>10}")
    print("-" * 65)

    for raw_field, samples in field_samples.items():
        clean_key = raw_field.replace("state__", "")
        result = classify_field(clean_key, classifier_artifact,
                                sample_values=samples)
        if result["confidence"] >= confidence_threshold:
            field_mapping[raw_field] = result["predicted"]
            print(f"  {raw_field:<26} {result['predicted']:<22} {result['confidence']*100:>8.1f}%")
        else:
            field_mapping[raw_field] = None  # unknown, skip
            print(f"  {raw_field:<26} {'unknown':<22} {result['confidence']*100:>8.1f}%  ← skipped")

    # ── Step 3: Build reverse mapping (semantic → raw field name) ─────────────
    semantic_to_raw = {}
    for raw_field, semantic in field_mapping.items():
        if semantic and semantic not in semantic_to_raw:
            semantic_to_raw[semantic] = raw_field.replace("state__", "")

    print(f"\nMapped {len(semantic_to_raw)} fields successfully")

    # ── Step 4: Load data using mapped field names ────────────────────────────
    def get(issue, semantic_name, default=None):
        raw_name = semantic_to_raw.get(semantic_name)
        if raw_name:
            return issue.get(raw_name, default)
        return default

    rows    = []
    skipped = 0

    for issue in raw:
        issue_id     = get(issue, "issue_id") or issue.get("id") or issue.get("key")
        issue_type   = get(issue, "issue_type", "task")
        story_points = get(issue, "story_points", 3)
        assignee     = get(issue, "assignee", "unknown")
        sprint_id    = get(issue, "sprint_id", "sprint_01")
        sprint_start = get(issue, "sprint_start_date") or get(issue, "sprint_id")
        sprint_end   = get(issue, "sprint_end_date") or get(issue, "sprint_id")
        title        = get(issue, "issue_title", "")
        committed    = get(issue, "committed", True)
        delivered    = get(issue, "delivered", False)
        states       = issue.get("states", [])

        if not issue_id or not states:
            skipped += 1
            continue

        for state in states:
            entered       = _parse_date(state.get(semantic_to_raw.get("state_start_date", "entered")))
            exited        = _parse_date(state.get(semantic_to_raw.get("state_end_date", "exited")))
            state_name    = state.get(semantic_to_raw.get("status", "state"), "unknown")

            if entered and exited:
                duration_days = (exited - entered).days + \
                                (exited - entered).seconds / 86400
            else:
                duration_days = None

            rows.append({
                "issue_id":      issue_id,
                "title":         title,
                "type":          issue_type,
                "story_points":  story_points,
                "assignee":      assignee,
                "sprint_id":     sprint_id,
                "sprint_start":  sprint_start,
                "sprint_end":    sprint_end,
                "committed":     committed,
                "delivered":     delivered,
                "state":         state_name,
                "entered":       state.get("entered"),
                "exited":        state.get("exited"),
                "duration_days": round(duration_days, 2) if duration_days else None,
            })

    df = pd.DataFrame(rows)

    if skipped:
        print(f"Skipped {skipped} records")

    print(f"DataFrame ready: {len(df)} rows, {df['issue_id'].nunique()} unique issues")
    return df


# ── SPRINT SUMMARY ────────────────────────────────────────────────────────────

def get_sprint_summary(df: pd.DataFrame) -> pd.DataFrame:
    issues = df.drop_duplicates(subset="issue_id")
    summary = issues.groupby("sprint_id").agg(
        total_committed=("committed", "sum"),
        total_delivered=("delivered", "sum"),
        total_story_points_committed=("story_points", "sum"),
        total_story_points_delivered=("story_points", lambda x:
            x[issues.loc[x.index, "delivered"]].sum()),
    ).reset_index()
    summary["delivery_rate_pct"] = (
        summary["total_delivered"] / summary["total_committed"] * 100
    ).round(1)
    return summary


# ── HELPERS ───────────────────────────────────────────────────────────────────

def _parse_date(date_str):
    if not date_str:
        return None
    try:
        return datetime.strptime(date_str, "%Y-%m-%d")
    except Exception:
        return None


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Standard load
    df = load_sprint_data("data/sprint_data.json")
    print("\nSprint summary:")
    print(get_sprint_summary(df).to_string(index=False))
