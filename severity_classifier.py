"""
severity_classifier.py
-----------------------
Replaces the hardcoded systemic/recurring classification in pattern_detector.py.

The old logic:
  "systemic" if pct >= 50 else "recurring"   ← single threshold, ignores everything else

The new logic:
  A Random Forest classifier trained on 8 features per bottleneck:
  - frequency_pct          : how often it appears across sprints
  - avg_issues_per_sprint  : average number of issues affected per sprint
  - is_trending_worse      : is the bottleneck getting worse over time?
  - consecutive_sprints    : longest run of consecutive sprints it appeared
  - severity_critical_ratio: fraction of flags that were critical (not just warning)
  - miss_rate_correlation  : does this bottleneck correlate with missed items?
  - sprints_in_second_half : did it persist into the second half of the window?
  - total_flags            : absolute number of flagged issues

Three output classes:
  - systemic   : structural problem, present consistently, needs process change
  - recurring  : appears often but not consistently, worth monitoring
  - isolated   : one-off, likely circumstantial

Usage:
  python3 severity_classifier.py        # train and save
  python3 severity_classifier.py --test # test with demo data
"""

import pickle
import argparse
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report


# ── SEVERITY CLASSES ──────────────────────────────────────────────────────────

SEVERITY_CLASSES = ["systemic", "recurring", "isolated"]


# ── FEATURE EXTRACTION ────────────────────────────────────────────────────────

def extract_bottleneck_features(
    state: str,
    sprint_results: list,
    total_sprints: int,
) -> dict:
    """
    Extracts 8 features for a single bottleneck state across all sprints.
    These replace the single frequency_pct >= 50 threshold.
    """
    # Which sprints had this state as a bottleneck
    sprints_with_state = []
    issues_per_sprint  = []
    critical_count     = 0
    total_flag_count   = 0
    missed_correlation = 0

    for i, result in enumerate(sprint_results):
        bottleneck_states = [b["state"] for b in result.get("bottlenecks", [])]
        flagged = [f for f in result.get("flagged_issues", []) if f.get("state") == state]

        if state in bottleneck_states:
            sprints_with_state.append(i)
            issues_per_sprint.append(len(flagged))

        for f in flagged:
            total_flag_count += 1
            if f.get("severity") == "critical":
                critical_count += 1

        # Correlation: did this sprint have both this bottleneck AND missed items?
        if state in bottleneck_states and result.get("missed_items"):
            missed_correlation += 1

    n_affected = len(sprints_with_state)
    frequency_pct = round(n_affected / total_sprints * 100, 1) if total_sprints else 0

    # Consecutive sprints (longest run)
    max_consecutive = 0
    current_run     = 0
    for i in range(total_sprints):
        if i in sprints_with_state:
            current_run += 1
            max_consecutive = max(max_consecutive, current_run)
        else:
            current_run = 0

    # Trending worse: compare first half vs second half frequency
    half = total_sprints // 2
    first_half_count  = sum(1 for s in sprints_with_state if s < half)
    second_half_count = sum(1 for s in sprints_with_state if s >= half)
    is_trending_worse = int(second_half_count > first_half_count)

    # Sprints in second half
    sprints_in_second_half = second_half_count / max(half, 1)

    # Avg issues per sprint it appeared
    avg_issues = round(np.mean(issues_per_sprint), 2) if issues_per_sprint else 0

    # Severity ratio
    critical_ratio = round(critical_count / total_flag_count, 2) if total_flag_count else 0

    # Miss correlation ratio
    miss_corr = round(missed_correlation / n_affected, 2) if n_affected else 0

    return {
        "frequency_pct":          frequency_pct,
        "avg_issues_per_sprint":  avg_issues,
        "is_trending_worse":      is_trending_worse,
        "consecutive_sprints":    max_consecutive,
        "severity_critical_ratio": critical_ratio,
        "miss_rate_correlation":  miss_corr,
        "sprints_in_second_half": sprints_in_second_half,
        "total_flags":            min(total_flag_count, 50),  # cap at 50
    }


def features_to_vector(features: dict) -> np.ndarray:
    keys = [
        "frequency_pct", "avg_issues_per_sprint", "is_trending_worse",
        "consecutive_sprints", "severity_critical_ratio",
        "miss_rate_correlation", "sprints_in_second_half", "total_flags",
    ]
    return np.array([features[k] for k in keys], dtype=np.float32)


# ── TRAINING DATA ─────────────────────────────────────────────────────────────

def generate_training_data(n_per_class=150):
    """
    Generate synthetic training examples for each severity class.
    Each class has a characteristic pattern of feature values.
    """
    import random
    random.seed(42)
    np.random.seed(42)

    X, y = [], []

    for _ in range(n_per_class):

        # ── SYSTEMIC ──────────────────────────────────────────────────────────
        # High frequency, high consecutive, trending worse or stable high,
        # strong correlation with missed items, significant critical flags
        X.append({
            "frequency_pct":           random.uniform(60, 100),
            "avg_issues_per_sprint":   random.uniform(4, 12),
            "is_trending_worse":       random.choice([0, 1, 1]),
            "consecutive_sprints":     random.randint(5, 12),
            "severity_critical_ratio": random.uniform(0.4, 1.0),
            "miss_rate_correlation":   random.uniform(0.5, 1.0),
            "sprints_in_second_half":  random.uniform(0.6, 1.0),
            "total_flags":             random.randint(20, 50),
        })
        y.append("systemic")

        # ── RECURRING ─────────────────────────────────────────────────────────
        # Medium frequency, moderate consecutive, mixed trend,
        # some correlation with missed items, mix of warning/critical
        X.append({
            "frequency_pct":           random.uniform(25, 65),
            "avg_issues_per_sprint":   random.uniform(1.5, 5),
            "is_trending_worse":       random.choice([0, 1]),
            "consecutive_sprints":     random.randint(2, 6),
            "severity_critical_ratio": random.uniform(0.1, 0.5),
            "miss_rate_correlation":   random.uniform(0.2, 0.6),
            "sprints_in_second_half":  random.uniform(0.3, 0.7),
            "total_flags":             random.randint(5, 22),
        })
        y.append("recurring")

        # ── ISOLATED ──────────────────────────────────────────────────────────
        # Low frequency, low consecutive, not trending worse,
        # weak correlation with missed items, mostly warnings
        X.append({
            "frequency_pct":           random.uniform(5, 30),
            "avg_issues_per_sprint":   random.uniform(0.5, 2.5),
            "is_trending_worse":       random.choice([0, 0, 1]),
            "consecutive_sprints":     random.randint(1, 3),
            "severity_critical_ratio": random.uniform(0.0, 0.25),
            "miss_rate_correlation":   random.uniform(0.0, 0.3),
            "sprints_in_second_half":  random.uniform(0.0, 0.4),
            "total_flags":             random.randint(1, 8),
        })
        y.append("isolated")

    return X, y


# ── TRAIN ─────────────────────────────────────────────────────────────────────

def train(model_path="data/severity_classifier.pkl"):
    print("Generating training data...")
    X_dicts, y = generate_training_data(n_per_class=150)
    X = np.array([features_to_vector(f) for f in X_dicts])
    print(f"  {len(X)} examples across {len(SEVERITY_CLASSES)} classes")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Training Random Forest...")
    clf = RandomForestClassifier(
        n_estimators=100,
        max_depth=6,
        random_state=42,
        class_weight="balanced",
    )
    clf.fit(X_train, y_train)

    print("\n── Evaluation ───────────────────────────────────────────────────")
    y_pred = clf.predict(X_test)
    print(classification_report(y_test, y_pred, zero_division=0))
    print(f"Train accuracy : {clf.score(X_train, y_train)*100:.1f}%")
    print(f"Test accuracy  : {clf.score(X_test, y_test)*100:.1f}%")

    cv = cross_val_score(clf, X, y, cv=5)
    print(f"Cross-val      : {cv.mean()*100:.1f}% ± {cv.std()*100:.1f}%")

    # Feature importances
    feature_names = list(features_to_vector({
        "frequency_pct": 0, "avg_issues_per_sprint": 0,
        "is_trending_worse": 0, "consecutive_sprints": 0,
        "severity_critical_ratio": 0, "miss_rate_correlation": 0,
        "sprints_in_second_half": 0, "total_flags": 0,
    }).shape and [
        "frequency_pct", "avg_issues_per_sprint", "is_trending_worse",
        "consecutive_sprints", "severity_critical_ratio",
        "miss_rate_correlation", "sprints_in_second_half", "total_flags",
    ])
    print("\n── Feature Importances ──────────────────────────────────────────")
    for name, imp in sorted(
        zip(feature_names, clf.feature_importances_),
        key=lambda x: x[1], reverse=True
    ):
        bar = "█" * int(imp * 40)
        print(f"  {name:<30} {imp:.3f}  {bar}")

    artifact = {"classifier": clf, "classes": SEVERITY_CLASSES}
    with open(model_path, "wb") as f:
        pickle.dump(artifact, f)
    print(f"\nModel saved to {model_path}")
    return artifact


# ── INFERENCE ─────────────────────────────────────────────────────────────────

def load_model(model_path="data/severity_classifier.pkl"):
    with open(model_path, "rb") as f:
        return pickle.load(f)


def classify_severity(features: dict, artifact: dict) -> dict:
    clf   = artifact["classifier"]
    vec   = features_to_vector(features).reshape(1, -1)
    probs = clf.predict_proba(vec)[0]
    classes = clf.classes_
    top_idx = np.argsort(probs)[::-1]
    return {
        "severity":   classes[top_idx[0]],
        "confidence": round(float(probs[top_idx[0]]), 4),
        "top_3": [
            {"class": classes[i], "confidence": round(float(probs[i]), 4)}
            for i in top_idx[:3]
        ]
    }


# ── MAIN ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()

    artifact = train()

    if args.test:
        print("\n── Demo: classifying real sprint bottlenecks ─────────────────────")
        test_cases = [
            {
                "name": "in_progress — appears in all 12 sprints, trending worse",
                "features": {
                    "frequency_pct": 100.0, "avg_issues_per_sprint": 8.0,
                    "is_trending_worse": 1, "consecutive_sprints": 12,
                    "severity_critical_ratio": 0.6, "miss_rate_correlation": 0.9,
                    "sprints_in_second_half": 1.0, "total_flags": 45,
                }
            },
            {
                "name": "qa — appears in 7 of 12 sprints, mixed trend",
                "features": {
                    "frequency_pct": 58.3, "avg_issues_per_sprint": 3.5,
                    "is_trending_worse": 0, "consecutive_sprints": 4,
                    "severity_critical_ratio": 0.3, "miss_rate_correlation": 0.5,
                    "sprints_in_second_half": 0.5, "total_flags": 18,
                }
            },
            {
                "name": "deployment — appears in 3 of 12 sprints, not trending worse",
                "features": {
                    "frequency_pct": 25.0, "avg_issues_per_sprint": 1.2,
                    "is_trending_worse": 0, "consecutive_sprints": 2,
                    "severity_critical_ratio": 0.1, "miss_rate_correlation": 0.2,
                    "sprints_in_second_half": 0.2, "total_flags": 4,
                }
            },
            {
                "name": "code_review — 50% frequency but improving in second half",
                "features": {
                    "frequency_pct": 50.0, "avg_issues_per_sprint": 2.8,
                    "is_trending_worse": 0, "consecutive_sprints": 3,
                    "severity_critical_ratio": 0.2, "miss_rate_correlation": 0.35,
                    "sprints_in_second_half": 0.3, "total_flags": 12,
                }
            },
        ]
        print(f"\n{'Bottleneck':<52} {'Old label':<12} {'New label':<12} {'Conf'}")
        print("-" * 85)
        for tc in test_cases:
            result = classify_severity(tc["features"], artifact)
            old = "systemic" if tc["features"]["frequency_pct"] >= 50 else "recurring"
            print(f"  {tc['name']:<50} {old:<12} {result['severity']:<12} {result['confidence']*100:.1f}%")
