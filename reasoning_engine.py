"""
reasoning_engine.py
--------------------
Classifies the ROOT CAUSE of a delay for a flagged issue.

Two steps:
  Step 1 — derive_features()
    Looks at raw sprint data and derives structured boolean/numeric
    inputs that describe the context around a delay.

  Step 2 — classify_root_cause()
    A trained classifier takes those features and outputs one of
    five root cause categories.

Root cause categories:
  1. scope_creep        — ticket added to sprint after sprint start
  2. assignee_overloaded — assignee was active on other tickets during delay
  3. late_handoff       — previous stage took too long, delay was inherited
  4. dependency_delay   — blocker or dependency mentioned in comments
  5. hygiene_issue      — state not updated for several days after transition

Usage:
  python3 reasoning_engine.py   # trains, evaluates, shows demo
"""

import pickle
import numpy as np
import json
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report
from collections import defaultdict

# State name normalisation map (same as single_sprint_report.py)
STATE_MAP = {
    "ready for qa": "qa", "ready_for_qa": "qa", "in qa": "qa", "in_qa": "qa",
    "testing": "qa", "in testing": "qa",
    "in development": "in_progress", "in_development": "in_progress",
    "in progress": "in_progress", "in_progress": "in_progress",
    "development": "in_progress", "active": "in_progress", "doing": "in_progress",
    "pr review": "code_review", "pr_review": "code_review",
    "in review": "code_review", "in_review": "code_review",
    "code review": "code_review", "code_review": "code_review",
    "dev done": "code_review", "dev_done": "code_review",
    "ready for review": "code_review",
    "to-do": "todo", "to do": "todo", "todo": "todo",
    "backlog": "todo", "open": "todo", "new": "todo",
    "ready for development": "todo", "ready_for_development": "todo",
    "deployment": "deployment", "deploying": "deployment",
    "pre prod": "deployment", "pre_prod": "deployment",
}




# ── ROOT CAUSE CATEGORIES ─────────────────────────────────────────────────────

ROOT_CAUSES = [
    "scope_creep",
    "assignee_overloaded",
    "late_handoff",
    "dependency_delay",
    "hygiene_issue",
]

# ── FEATURE DERIVATION ────────────────────────────────────────────────────────

def parse_date(date_str):
    if not date_str:
        return None
    for fmt in ["%Y-%m-%d", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S",
                "%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%d %H:%M:%S.%f"]:
        try:
            return datetime.strptime(str(date_str)[:26], fmt)
        except:
            continue
    return None


def derive_features(
    flagged_issue: dict,
    flagged_state: str,
    all_issues: list,
    baselines: dict,
    comments: list = None,
) -> dict:
    """
    Derives structured features for a flagged issue + state combination.

    Args:
        flagged_issue : the issue dict that was flagged
        flagged_state : which state was delayed (e.g. "qa")
        all_issues    : all issues in the sprint (to check assignee activity)
        baselines     : computed baselines from baseline_engine
        comments      : optional list of comment strings for the issue

    Returns a dict of 12 structured features.
    """

    # ── Find the delayed state in the issue ───────────────────────────────────
    states = flagged_issue.get("states", [])
    delayed_state_data = None
    prev_state_data    = None

    for i, s in enumerate(states):
        # Match on raw state name OR normalised name for flexibility
        s_raw  = s.get("state", "")
        s_norm = STATE_MAP.get(s_raw.lower().strip(), s_raw.lower().strip())
        fs_norm = STATE_MAP.get(flagged_state.lower().strip(), flagged_state.lower().strip())
        if s_raw == flagged_state or s_norm == fs_norm:
            delayed_state_data = s
            prev_state_data    = states[i - 1] if i > 0 else None
            break

    if not delayed_state_data:
        return _empty_features()

    entered = parse_date(delayed_state_data.get("entered"))
    exited  = parse_date(delayed_state_data.get("exited"))
    sprint_start = parse_date(flagged_issue.get("sprint_start"))
    sprint_end   = parse_date(flagged_issue.get("sprint_end"))
    # Use first state entry as proxy for when ticket was added to sprint
    # Real Jira data rarely has created_at — states[0].entered is more reliable
    first_state_entered = parse_date(
        states[0].get("entered") if states else None
    )
    issue_created = first_state_entered or parse_date(
        flagged_issue.get("created_at") or flagged_issue.get("sprint_start")
    )
    assignee    = flagged_issue.get("assignee", "")
    issue_type  = flagged_issue.get("type", "")
    issue_id    = flagged_issue.get("issue_id", "")

    # Actual duration in this state
    actual_duration = (
        (exited - entered).days if entered and exited else None
    )

    # Baseline duration for this issue type + state
    baseline_key = f"{issue_type}::{flagged_state}"
    baseline = baselines.get(baseline_key, {})
    baseline_median = baseline.get("median", 2.0)
    baseline_p90    = baseline.get("p90", 5.0)

    # ── FEATURE 1: scope_creep_flag ───────────────────────────────────────────
    # Was this ticket added to the sprint AFTER the sprint started?
    # Proxy: issue created date is more than 1 day after sprint start
    scope_creep_flag = 0
    if issue_created and sprint_start:
        days_after_start = (issue_created - sprint_start).days
        if days_after_start > 1:
            scope_creep_flag = 1

    # ── FEATURE 2: assignee_concurrent_issues ─────────────────────────────────
    # How many OTHER tickets was the assignee active on during the delay window?
    assignee_concurrent = 0
    if entered and exited and assignee:
        for other in all_issues:
            if other.get("issue_id") == issue_id:
                continue
            if other.get("assignee") != assignee:
                continue
            # Check if any state of the other issue overlaps with delay window
            for s in other.get("states", []):
                s_entered = parse_date(s.get("entered"))
                s_exited  = parse_date(s.get("exited"))
                if s_entered and s_exited:
                    # Overlap check
                    if s_entered < exited and s_exited > entered:
                        assignee_concurrent += 1
                        break

    # ── FEATURE 3: assignee_overloaded_flag ──────────────────────────────────
    assignee_overloaded_flag = 1 if assignee_concurrent >= 3 else 0

    # ── FEATURE 4: prev_stage_delay_days ─────────────────────────────────────
    # How late was the PREVIOUS stage relative to its baseline?
    prev_stage_delay = 0.0
    if prev_state_data:
        prev_entered = parse_date(prev_state_data.get("entered"))
        prev_exited  = parse_date(prev_state_data.get("exited"))
        if prev_entered and prev_exited:
            prev_duration = (prev_exited - prev_entered).days
            prev_key = f"{issue_type}::{prev_state_data['state']}"
            prev_baseline = baselines.get(prev_key, {})
            prev_median   = prev_baseline.get("median", 2.0)
            prev_stage_delay = max(0, prev_duration - prev_median)

    # ── FEATURE 5: late_handoff_flag ─────────────────────────────────────────
    late_handoff_flag = 1 if prev_stage_delay > 2.0 else 0

    # ── FEATURE 6 & 7: dependency/blocker keywords in comments ───────────────
    blocker_keywords  = ["blocked", "blocker", "waiting", "dependency",
                         "depends on", "waiting for", "on hold", "blocked by"]
    comments_text = " ".join(comments or []).lower()
    dependency_flag = int(any(kw in comments_text for kw in blocker_keywords))

    # ── FEATURE 8: hygiene_issue_flag ────────────────────────────────────────
    # State change happened but ticket was not updated for > 2 days
    # Proxy: actual duration is very long but exited date is null (still open)
    # OR duration is suspiciously round (e.g. exactly 7 days = weekly batch update)
    hygiene_flag = 0
    if actual_duration:
        if actual_duration > baseline_p90 and actual_duration % 7 == 0:
            hygiene_flag = 1  # Suspiciously weekly — probably batch updated
        if not delayed_state_data.get("exited"):
            hygiene_flag = 1  # State still open = possibly forgotten

    # ── FEATURE 9: delay_severity ─────────────────────────────────────────────
    # How much over baseline is this delay? (normalised)
    delay_severity = 0.0
    if actual_duration and baseline_median:
        delay_severity = min((actual_duration - baseline_median) / baseline_median, 3.0)
        delay_severity = max(0.0, delay_severity)

    # ── FEATURE 10: story_points_large ───────────────────────────────────────
    # Large items are more likely to have scope creep or overload
    story_points = flagged_issue.get("story_points", 3)
    story_points_large = 1 if story_points >= 8 else 0

    # ── FEATURE 11: is_bug ───────────────────────────────────────────────────
    is_bug = 1 if issue_type == "bug" else 0

    # ── FEATURE 12: stage_is_qa_or_review ────────────────────────────────────
    stage_is_qa_or_review = 1 if flagged_state in ["qa", "code_review"] else 0

    return {
        "scope_creep_flag":         scope_creep_flag,
        "assignee_concurrent":      min(assignee_concurrent, 10),  # cap at 10
        "assignee_overloaded_flag": assignee_overloaded_flag,
        "prev_stage_delay_days":    round(prev_stage_delay, 2),
        "late_handoff_flag":        late_handoff_flag,
        "dependency_flag":          dependency_flag,
        "hygiene_flag":             hygiene_flag,
        "delay_severity":           round(delay_severity, 2),
        "story_points_large":       story_points_large,
        "is_bug":                   is_bug,
        "stage_is_qa_or_review":    stage_is_qa_or_review,
        "assignee_concurrent_norm": min(assignee_concurrent / 5.0, 1.0),
    }


def _empty_features():
    return {k: 0 for k in [
        "scope_creep_flag", "assignee_concurrent", "assignee_overloaded_flag",
        "prev_stage_delay_days", "late_handoff_flag", "dependency_flag",
        "hygiene_flag", "delay_severity", "story_points_large",
        "is_bug", "stage_is_qa_or_review", "assignee_concurrent_norm",
    ]}


def features_to_vector(features: dict) -> np.ndarray:
    keys = [
        "scope_creep_flag", "assignee_concurrent", "assignee_overloaded_flag",
        "prev_stage_delay_days", "late_handoff_flag", "dependency_flag",
        "hygiene_flag", "delay_severity", "story_points_large",
        "is_bug", "stage_is_qa_or_review", "assignee_concurrent_norm",
    ]
    return np.array([features[k] for k in keys], dtype=np.float32)


# ── SYNTHETIC TRAINING DATA ───────────────────────────────────────────────────

def generate_training_data(n_per_class=120):
    """
    Generate synthetic training examples for each root cause.

    KEY IMPROVEMENT over v1:
    - scope_creep_flag can be 1 for non-scope-creep causes (mixed signals)
    - When assignee is overloaded AND ticket was added late, primary = overloaded
    - Adds realistic noise so model generalises to real Jira data
    - Scope creep is characterised by: added late + LOW overload + LOW other signals
    """
    import random
    random.seed(42)
    np.random.seed(42)

    X, y = [], []

    for _ in range(n_per_class):

        # ── scope_creep ───────────────────────────────────────────────────────
        # Added late + low overload + low other signals = scope creep
        # Primary signal: ticket was added to sprint after start
        # Secondary: no overload, no dependency, no handoff issue
        X.append({
            "scope_creep_flag":         1,
            "assignee_concurrent":      random.randint(0, 2),   # LOW concurrent
            "assignee_overloaded_flag": 0,
            "prev_stage_delay_days":    round(random.uniform(0, 0.8), 2),
            "late_handoff_flag":        0,
            "dependency_flag":          0,
            "hygiene_flag":             0,
            "delay_severity":           round(random.uniform(0.3, 2.5), 2),
            "story_points_large":       random.choice([1, 1, 0]),
            "is_bug":                   random.choice([0, 1]),
            "stage_is_qa_or_review":    random.choice([0, 1]),
            "assignee_concurrent_norm": round(random.uniform(0, 0.3), 2),
        })
        y.append("scope_creep")

        # ── assignee_overloaded ───────────────────────────────────────────────
        # High concurrent issues is the PRIMARY signal
        # scope_creep_flag can be 0 OR 1 — overload is still the root cause
        # Because: even if ticket was added late, the delay is because
        # the assignee was too busy, not because of the scope change itself
        sc_flag = random.choice([0, 0, 0, 1])  # Sometimes added late too
        X.append({
            "scope_creep_flag":         sc_flag,
            "assignee_concurrent":      random.randint(4, 10),   # HIGH concurrent
            "assignee_overloaded_flag": 1,
            "prev_stage_delay_days":    round(random.uniform(0, 1.5), 2),
            "late_handoff_flag":        0,
            "dependency_flag":          0,
            "hygiene_flag":             0,
            "delay_severity":           round(random.uniform(0.5, 2.5), 2),
            "story_points_large":       random.choice([0, 1]),
            "is_bug":                   random.choice([0, 1]),
            "stage_is_qa_or_review":    random.choice([0, 1]),
            "assignee_concurrent_norm": round(random.uniform(0.6, 1.0), 2),
        })
        y.append("assignee_overloaded")

        # ── late_handoff ──────────────────────────────────────────────────────
        # Previous stage significantly delayed — the bottleneck is upstream
        # scope_creep_flag can be 0 or 1 but late_handoff_flag dominates
        sc_flag = random.choice([0, 0, 1])
        X.append({
            "scope_creep_flag":         sc_flag,
            "assignee_concurrent":      random.randint(0, 3),
            "assignee_overloaded_flag": 0,
            "prev_stage_delay_days":    round(random.uniform(2.5, 7.0), 2), # HIGH
            "late_handoff_flag":        1,
            "dependency_flag":          0,
            "hygiene_flag":             0,
            "delay_severity":           round(random.uniform(0.3, 1.5), 2),
            "story_points_large":       random.choice([0, 1]),
            "is_bug":                   random.choice([0, 1]),
            "stage_is_qa_or_review":    1,
            "assignee_concurrent_norm": round(random.uniform(0, 0.4), 2),
        })
        y.append("late_handoff")

        # ── dependency_delay ──────────────────────────────────────────────────
        # Blocker keywords in comments — external dependency stalling progress
        # dependency_flag=1 is the strongest signal
        sc_flag = random.choice([0, 0, 1])
        X.append({
            "scope_creep_flag":         sc_flag,
            "assignee_concurrent":      random.randint(0, 3),
            "assignee_overloaded_flag": 0,
            "prev_stage_delay_days":    round(random.uniform(0, 1.5), 2),
            "late_handoff_flag":        0,
            "dependency_flag":          1,              # KEY signal
            "hygiene_flag":             0,
            "delay_severity":           round(random.uniform(1.0, 3.0), 2),
            "story_points_large":       random.choice([0, 1]),
            "is_bug":                   random.choice([0, 1]),
            "stage_is_qa_or_review":    random.choice([0, 1]),
            "assignee_concurrent_norm": round(random.uniform(0, 0.4), 2),
        })
        y.append("dependency_delay")

        # ── hygiene_issue ─────────────────────────────────────────────────────
        # Ticket state not updated — delay is a tracking issue not real delay
        # hygiene_flag=1 is the key signal, all others low
        X.append({
            "scope_creep_flag":         random.choice([0, 0, 1]),
            "assignee_concurrent":      random.randint(0, 2),
            "assignee_overloaded_flag": 0,
            "prev_stage_delay_days":    round(random.uniform(0, 0.5), 2),
            "late_handoff_flag":        0,
            "dependency_flag":          0,
            "hygiene_flag":             1,              # KEY signal
            "delay_severity":           round(random.uniform(0.5, 2.0), 2),
            "story_points_large":       random.choice([0, 1]),
            "is_bug":                   random.choice([0, 1]),
            "stage_is_qa_or_review":    random.choice([0, 1]),
            "assignee_concurrent_norm": round(random.uniform(0, 0.2), 2),
        })
        y.append("hygiene_issue")

    return X, y


# ── TRAIN ─────────────────────────────────────────────────────────────────────

def train(model_path="data/reasoning_engine.pkl"):
    print("Generating synthetic training data...")
    X_dicts, y = generate_training_data(n_per_class=120)
    X = np.array([features_to_vector(f) for f in X_dicts])
    print(f"  {len(X)} examples across {len(ROOT_CAUSES)} root cause categories")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Training Random Forest classifier...")
    clf = RandomForestClassifier(
        n_estimators=100,
        max_depth=8,
        random_state=42,
        class_weight="balanced",
    )
    clf.fit(X_train, y_train)

    print("\n── Evaluation ───────────────────────────────────────────────────")
    y_pred = clf.predict(X_test)
    print(classification_report(y_test, y_pred, zero_division=0))
    print(f"Train accuracy : {clf.score(X_train, y_train)*100:.1f}%")
    print(f"Test accuracy  : {clf.score(X_test, y_test)*100:.1f}%")

    # Cross validation
    cv_scores = cross_val_score(clf, X, y, cv=5)
    print(f"Cross-val (5-fold): {cv_scores.mean()*100:.1f}% ± {cv_scores.std()*100:.1f}%")

    # Feature importance
    feature_names = list(_empty_features().keys())
    importances = clf.feature_importances_
    print("\n── Feature Importances ──────────────────────────────────────────")
    for name, imp in sorted(zip(feature_names, importances),
                             key=lambda x: x[1], reverse=True):
        bar = "█" * int(imp * 40)
        print(f"  {name:<30} {imp:.3f}  {bar}")

    artifact = {"classifier": clf, "root_causes": ROOT_CAUSES}
    with open(model_path, "wb") as f:
        pickle.dump(artifact, f)
    print(f"\nModel saved to {model_path}")
    return artifact


# ── INFERENCE ─────────────────────────────────────────────────────────────────

def load_model(model_path="data/reasoning_engine.pkl"):
    with open(model_path, "rb") as f:
        return pickle.load(f)


def classify_root_cause(features: dict, artifact: dict) -> dict:
    """
    Given derived features for a flagged issue, classify the root cause.
    Returns predicted root cause + confidence + top 3.
    """
    clf    = artifact["classifier"]
    vec    = features_to_vector(features).reshape(1, -1)
    probs  = clf.predict_proba(vec)[0]
    classes= clf.classes_
    top_idx= np.argsort(probs)[::-1]

    return {
        "root_cause":  classes[top_idx[0]],
        "confidence":  round(float(probs[top_idx[0]]), 4),
        "top_3": [
            {"cause": classes[i], "confidence": round(float(probs[i]), 4)}
            for i in top_idx[:3]
        ],
        "features_used": features,
    }


# ── DEMO ──────────────────────────────────────────────────────────────────────

def run_demo(artifact):
    print("\n── Root Cause Classification Demo ───────────────────────────────")
    print("Each scenario shows the derived features and the classified root cause\n")

    scenarios = [
        {
            "name": "Gokul's example — assignee working on other tickets",
            "description": "QA delay: ticket sat in 'Ready for QA' for 4 days. "
                           "Gokul was making edits to 5 other tickets during that window.",
            "features": {
                "scope_creep_flag":         0,
                "assignee_concurrent":      5,
                "assignee_overloaded_flag": 1,
                "prev_stage_delay_days":    0.5,
                "late_handoff_flag":        0,
                "dependency_flag":          0,
                "hygiene_flag":             0,
                "delay_severity":           1.2,
                "story_points_large":       0,
                "is_bug":                   1,
                "stage_is_qa_or_review":    1,
                "assignee_concurrent_norm": 1.0,
            },
        },
        {
            "name": "Scope creep — ticket added after sprint started",
            "description": "Story added on day 3 of a 14-day sprint. "
                           "Ended up not delivered.",
            "features": {
                "scope_creep_flag":         1,
                "assignee_concurrent":      2,
                "assignee_overloaded_flag": 0,
                "prev_stage_delay_days":    0.2,
                "late_handoff_flag":        0,
                "dependency_flag":          0,
                "hygiene_flag":             0,
                "delay_severity":           1.8,
                "story_points_large":       1,
                "is_bug":                   0,
                "stage_is_qa_or_review":    0,
                "assignee_concurrent_norm": 0.4,
            },
        },
        {
            "name": "Late handoff — code review took too long",
            "description": "Code review took 6 days vs baseline of 2. "
                           "By the time it reached QA the sprint was almost over.",
            "features": {
                "scope_creep_flag":         0,
                "assignee_concurrent":      1,
                "assignee_overloaded_flag": 0,
                "prev_stage_delay_days":    4.0,
                "late_handoff_flag":        1,
                "dependency_flag":          0,
                "hygiene_flag":             0,
                "delay_severity":           0.8,
                "story_points_large":       0,
                "is_bug":                   0,
                "stage_is_qa_or_review":    1,
                "assignee_concurrent_norm": 0.2,
            },
        },
        {
            "name": "Dependency delay — waiting on external team",
            "description": "Comment says 'blocked by backend API team'. "
                           "Ticket stalled in in_progress for 7 days.",
            "features": {
                "scope_creep_flag":         0,
                "assignee_concurrent":      1,
                "assignee_overloaded_flag": 0,
                "prev_stage_delay_days":    0.3,
                "late_handoff_flag":        0,
                "dependency_flag":          1,
                "hygiene_flag":             0,
                "delay_severity":           2.5,
                "story_points_large":       1,
                "is_bug":                   0,
                "stage_is_qa_or_review":    0,
                "assignee_concurrent_norm": 0.2,
            },
        },
        {
            "name": "Hygiene issue — state not updated",
            "description": "Ticket shows 7 days in QA but assignee says "
                           "it was done in 2 days. State just was not updated.",
            "features": {
                "scope_creep_flag":         0,
                "assignee_concurrent":      1,
                "assignee_overloaded_flag": 0,
                "prev_stage_delay_days":    0.1,
                "late_handoff_flag":        0,
                "dependency_flag":          0,
                "hygiene_flag":             1,
                "delay_severity":           1.5,
                "story_points_large":       0,
                "is_bug":                   1,
                "stage_is_qa_or_review":    1,
                "assignee_concurrent_norm": 0.2,
            },
        },
    ]

    for scenario in scenarios:
        result = classify_root_cause(scenario["features"], artifact)
        print(f"Scenario: {scenario['name']}")
        print(f"Context:  {scenario['description']}")
        print(f"Root cause: {result['root_cause'].upper()}  ({result['confidence']*100:.1f}% confidence)")
        print(f"Top 3:")
        for t in result["top_3"]:
            bar = "█" * int(t["confidence"] * 30)
            print(f"  {t['cause']:<25} {t['confidence']*100:>5.1f}%  {bar}")
        print()


# ── MAIN ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    artifact = train()
    run_demo(artifact)
