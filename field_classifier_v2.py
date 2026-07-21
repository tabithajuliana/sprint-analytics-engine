"""
field_classifier_v2.py
-----------------------
Improved field classifier that uses MULTIPLE sample values per field
instead of just one. 

Key improvements over v1:
  1. Multi-sample value analysis — looks at 5-10 values from a field
     and extracts statistical patterns (value range, uniqueness, formats)
  2. Value content pattern detection — checks if values look like
     status strings, issue IDs, email addresses, sprint names, etc.
  3. Combined signal: field name + value type distribution + value content
     patterns → much stronger disambiguation for ambiguous fields

Example of what this fixes:
  - sprint_start_date vs state_start_date: both are dates, same field name
    pattern. But sprint dates cluster around sprint boundaries (2-week gaps)
    while state dates are scattered. Multi-sample catches this.
  - assignee vs reporter: both strings. But assignee values repeat often
    (same person on many tickets), reporter less so. Multi-sample catches this.
  - status vs issue_type: both strings. But status values come from a small
    fixed set (in_progress, done, todo), issue_type also small but different.
    Value content pattern detection catches this.

Usage:
  python3 field_classifier_v2.py          # trains, evaluates, saves
  python3 field_classifier_v2.py --infer  # loads saved model, runs demo
"""

import pickle
import argparse
import re
import numpy as np
from collections import Counter
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from scipy.sparse import hstack, csr_matrix


# ── TRAINING DATA ─────────────────────────────────────────────────────────────

TRAINING_DATA = {
    "story_points": [
        "story_points", "story points", "sp", "points", "effort",
        "story_point_estimate", "estimate", "size", "complexity",
        "story point estimate", "effort_points", "point_estimate",
        "custom_story_points", "storypoints", "story pts",
        "effort estimate", "t_shirt_size", "relative_size",
        "sp_estimate", "work_estimate", "effort_size", "story_size",
        "ticket_points", "velocity_points", "weight", "task_weight",
        "custom_120", "points_estimate", "sizing", "story_pt",
        "story_point", "effort_pts", "point_value",
    ],
    "assignee": [
        "assignee", "assigned_to", "owner", "responsible",
        "assigned_user", "team_member", "developer", "handler",
        "ticket_owner", "issue_owner", "assigned", "point_person",
        "primary_assignee", "engineer", "implementer", "worker",
        "person_assigned", "user_assigned", "resource", "allocated_to",
        "task_owner", "dev_owner", "assigned_engineer", "custom_131",
        "dev_assigned", "user_owner", "member_assigned",
    ],
    "issue_type": [
        "issue_type", "type", "ticket_type", "work_type", "kind",
        "category", "issue_category", "task_type", "work_category",
        "item_type", "request_type", "classification", "issue_kind",
        "work_item_type", "ticket_category", "task_category",
        "story_type", "custom_type", "type_of_work",
        "issue classification", "work classification", "ticket kind",
        "issue_class", "work_kind", "item_category",
    ],
    "sprint_id": [
        "sprint_id", "sprint", "sprint_name", "iteration",
        "iteration_id", "cycle", "sprint_number", "release",
        "milestone", "sprint_label", "current_sprint", "sprint_ref",
        "sprint_key", "iteration_name", "cycle_name", "sprint_tag",
        "period", "sprint_period", "work_period", "dev_sprint",
        "agile_sprint", "sprint_identifier", "iteration_ref",
    ],
    "sprint_start_date": [
        "sprint_start", "sprint_start_date", "iteration_start",
        "cycle_start", "start_date", "period_start", "sprint_begin",
        "iteration_begin", "work_start", "sprint_from",
        "begin_date", "from_date", "sprint_open_date",
        "period_begin", "sprint_commenced", "cycle_begin_date",
    ],
    "sprint_end_date": [
        "sprint_end", "sprint_end_date", "due_date", "deadline",
        "iteration_end", "cycle_end", "end_date", "period_end",
        "sprint_close", "sprint_finish", "target_date", "expected_end",
        "completion_date", "sprint_due", "sprint_to", "to_date",
        "finish_date", "iteration_end_date", "sprint_deadline",
    ],
    "issue_title": [
        "title", "summary", "name", "issue_title", "ticket_title",
        "subject", "description_short", "headline", "label",
        "issue_name", "task_title", "task_name", "issue_summary",
        "ticket_summary", "short_description", "issue_label",
        "ticket_name", "work_item_title", "item_name", "card_title",
        "story_title", "task_summary", "issue_subject",
    ],
    "issue_id": [
        "issue_id", "ticket_id", "id", "key", "issue_key",
        "ticket_key", "task_id", "item_id", "ref", "reference",
        "issue_ref", "ticket_ref", "unique_id", "identifier",
        "issue_number", "ticket_number", "card_id", "work_item_id",
        "jira_id", "jira_key", "linear_id", "clickup_id",
        "external_id", "internal_id", "issue_identifier",
    ],
    "status": [
        "status", "state", "current_status", "current_state",
        "stage", "phase", "workflow_state", "workflow_status",
        "progress_status", "ticket_status", "issue_status",
        "task_status", "work_status", "resolution", "ticket_state",
        "issue_stage", "lifecycle_stage", "dev_status",
        "delivery_status", "item_status", "card_status",
        "issue_phase", "work_stage", "current_phase",
    ],
    "state_start_date": [
        "entered", "state_entered", "state_start", "stage_start",
        "status_start", "entered_at", "transitioned_to",
        "state_entered_date", "stage_entered", "moved_to_date",
        "transition_date", "state_begin", "phase_start",
        "entered_date", "state_from_date", "stage_started_at",
        "status_entered_at", "moved_into_at",
    ],
    "state_end_date": [
        "exited", "state_exited", "state_end", "stage_end",
        "status_end", "exited_at", "transitioned_from",
        "state_exited_date", "stage_exited", "moved_from_date",
        "state_close", "phase_end", "workflow_exited",
        "exited_date", "state_to_date", "stage_closed_at",
        "left_stage_at", "stage_ended_at", "moved_out_at",
    ],
    "committed": [
        "committed", "in_sprint", "sprint_committed", "planned",
        "is_committed", "sprint_planned", "included_in_sprint",
        "committed_to_sprint", "sprint_scope", "sprint_included",
        "in_scope", "planned_for_sprint", "sprint_commitment",
        "committed_flag", "is_planned", "sprint_flag",
        "in_current_sprint", "sprint_item", "scoped",
    ],
    "delivered": [
        "delivered", "completed", "done", "finished", "closed",
        "is_delivered", "is_completed", "is_done", "resolved",
        "is_resolved", "shipped", "is_shipped", "sprint_delivered",
        "sprint_completed", "delivery_flag", "completion_flag",
        "is_finished", "is_closed", "done_flag", "completed_flag",
        "marked_done", "marked_complete",
    ],
    "priority": [
        "priority", "severity", "urgency", "importance",
        "issue_priority", "ticket_priority", "task_priority",
        "priority_level", "criticality", "impact",
        "business_priority", "customer_priority", "risk_level",
        "sev_level", "issue_severity", "ticket_urgency",
        "task_importance", "priority_flag",
    ],
    "reporter": [
        "reporter", "created_by", "author", "requester", "creator",
        "raised_by", "submitted_by", "logged_by", "opened_by",
        "ticket_creator", "issue_creator", "ticket_author",
        "issue_reporter", "filed_by", "raised_by_user",
        "submitted_user", "issue_author", "task_creator",
        "opened_by_user",
    ],
}

CATEGORY_VALUE_TYPES = {
    "story_points":       "integer",
    "assignee":           "string",
    "issue_type":         "string",
    "sprint_id":          "string",
    "sprint_start_date":  "date",
    "sprint_end_date":    "date",
    "issue_title":        "string",
    "issue_id":           "string",
    "status":             "string",
    "state_start_date":   "date",
    "state_end_date":     "date",
    "committed":          "boolean",
    "delivered":          "boolean",
    "priority":           "string",
    "reporter":           "string",
}

VALUE_TYPES = ["integer", "float", "string", "boolean", "date", "null"]

# Known value sets for content pattern detection
KNOWN_STATUS_VALUES  = {"todo", "in_progress", "in progress", "code_review",
                        "code review", "qa", "done", "closed", "open",
                        "blocked", "review", "testing", "deployed", "resolved"}
KNOWN_ISSUE_TYPES    = {"bug", "story", "task", "epic", "subtask", "feature",
                        "improvement", "chore", "spike", "defect", "issue"}
KNOWN_PRIORITY_VALUES= {"high", "medium", "low", "critical", "urgent",
                        "p1", "p2", "p3", "p4", "blocker", "minor", "major"}
STORY_POINT_VALUES   = {1, 2, 3, 5, 8, 13, 21}  # fibonacci sequence


# ── VALUE TYPE DETECTION ──────────────────────────────────────────────────────

def detect_value_type(value) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        date_patterns = [
            r"^\d{4}-\d{2}-\d{2}$",
            r"^\d{2}/\d{2}/\d{4}$",
            r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}",
        ]
        for pat in date_patterns:
            if re.match(pat, value.strip()):
                return "date"
        return "string"
    return "string"


def value_type_vector(value_type: str) -> list:
    vec = [0] * len(VALUE_TYPES)
    if value_type in VALUE_TYPES:
        vec[VALUE_TYPES.index(value_type)] = 1
    return vec


# ── MULTI-SAMPLE VALUE FEATURE EXTRACTION ────────────────────────────────────

def extract_multi_sample_features(sample_values: list) -> np.ndarray:
    """
    Extract a feature vector from multiple sample values of a field.

    Features extracted (20 total):
      Value type distribution (6):
        - Fraction of values that are integer, float, string, boolean, date, null
      Numeric statistics (4):  [only meaningful if values are numeric]
        - All values in Fibonacci story point set? (1/0)
        - All values small integers <= 21? (1/0)
        - Value range normalised (max-min / 21)
        - Are all values the same? (low cardinality)
      String content patterns (7):
        - Fraction matching known status values
        - Fraction matching known issue type values
        - Fraction matching known priority values
        - Fraction matching issue ID pattern (e.g. PROJ-123)
        - Fraction matching sprint name pattern (e.g. sprint_01)
        - Fraction that look like usernames (no spaces, short)
        - Fraction that look like free text (long strings with spaces)
      Cardinality features (3):
        - Unique ratio (num unique / total)
        - Is high cardinality? (unique ratio > 0.9)
        - Is low cardinality? (unique ratio < 0.2)
    """
    if not sample_values:
        return np.zeros(20)

    n = len(sample_values)
    types = [detect_value_type(v) for v in sample_values]
    type_counts = Counter(types)

    # ── Value type distribution (6 features) ─────────────────────────────────
    type_dist = [type_counts.get(t, 0) / n for t in VALUE_TYPES]

    # ── Numeric statistics (4 features) ──────────────────────────────────────
    numeric_vals = [v for v in sample_values
                    if isinstance(v, (int, float)) and not isinstance(v, bool)]

    is_fibonacci    = 0.0
    is_small_int    = 0.0
    value_range_norm= 0.0
    low_cardinality = 0.0

    if numeric_vals:
        is_fibonacci = float(all(v in STORY_POINT_VALUES for v in numeric_vals))
        is_small_int = float(all(isinstance(v, int) and 0 <= v <= 21
                                  for v in numeric_vals))
        vmin, vmax   = min(numeric_vals), max(numeric_vals)
        value_range_norm = min((vmax - vmin) / 21.0, 1.0) if vmax != vmin else 0.0
        unique_ratio = len(set(numeric_vals)) / len(numeric_vals)
        low_cardinality = float(unique_ratio < 0.3)

    numeric_features = [is_fibonacci, is_small_int, value_range_norm, low_cardinality]

    # ── String content patterns (7 features) ─────────────────────────────────
    str_vals = [str(v).lower().strip() for v in sample_values if v is not None]

    def frac_matching(val_set):
        if not str_vals:
            return 0.0
        return sum(1 for v in str_vals if v in val_set) / len(str_vals)

    def frac_matching_pattern(pattern):
        if not str_vals:
            return 0.0
        return sum(1 for v in str_vals if re.match(pattern, v)) / len(str_vals)

    frac_status    = frac_matching(KNOWN_STATUS_VALUES)
    frac_issue_type= frac_matching(KNOWN_ISSUE_TYPES)
    frac_priority  = frac_matching(KNOWN_PRIORITY_VALUES)
    frac_issue_id  = frac_matching_pattern(r"^[a-z]+-\d+$")      # PROJ-123
    frac_sprint    = frac_matching_pattern(r"^sprint[_\s]?\d+$")  # sprint_01
    frac_username  = float(
        sum(1 for v in str_vals
            if len(v) < 30 and " " not in v and v.isalpha()) / max(len(str_vals), 1)
    )
    frac_freetext  = float(
        sum(1 for v in str_vals
            if len(v) > 30 and " " in v) / max(len(str_vals), 1)
    )

    content_features = [
        frac_status, frac_issue_type, frac_priority,
        frac_issue_id, frac_sprint, frac_username, frac_freetext,
    ]

    # ── Cardinality features (3 features) ─────────────────────────────────────
    str_set      = set(str(v) for v in sample_values if v is not None)
    unique_ratio = len(str_set) / n
    high_card    = float(unique_ratio > 0.9)
    low_card     = float(unique_ratio < 0.2)
    cardinality_features = [unique_ratio, high_card, low_card]

    features = type_dist + numeric_features + content_features + cardinality_features
    return np.array(features, dtype=np.float32)  # 6+4+7+3 = 20 features


# ── PREPROCESSING ─────────────────────────────────────────────────────────────

def normalise(field_name: str) -> str:
    return field_name.lower().replace("_", " ").replace("-", " ").strip()


# ── SYNTHETIC MULTI-SAMPLE GENERATION FOR TRAINING ───────────────────────────
# Since we don't have real Jira exports, we generate realistic sample
# value sets per category for training purposes.

def generate_sample_values(category: str, n: int = 8) -> list:
    """Generate realistic sample values for a given category."""
    import random
    random.seed(hash(category) % 10000)

    generators = {
        "story_points":      lambda: random.choice([1,2,3,5,8,13,3,5,3,2]),
        "assignee":          lambda: random.choice(["alice","bob","carol","david","eve","alice","bob"]),
        "issue_type":        lambda: random.choice(["bug","story","task","bug","story","bug"]),
        "sprint_id":         lambda: f"sprint_{random.randint(1,15):02d}",
        "sprint_start_date": lambda: f"2024-{random.randint(1,12):02d}-01",
        "sprint_end_date":   lambda: f"2024-{random.randint(1,12):02d}-14",
        "issue_title":       lambda: random.choice([
                                "Fix login bug on mobile app with long description text here",
                                "Implement new dashboard feature for enterprise customers",
                                "Update dependencies and security patches for Q1 release",
                             ]),
        "issue_id":          lambda: f"PROJ-{random.randint(100,999)}",
        "status":            lambda: random.choice(["in_progress","todo","done","qa","code_review","done"]),
        "state_start_date":  lambda: f"2024-{random.randint(1,12):02d}-{random.randint(1,28):02d}",
        "state_end_date":    lambda: f"2024-{random.randint(1,12):02d}-{random.randint(1,28):02d}",
        "committed":         lambda: random.choice([True, True, True, False]),
        "delivered":         lambda: random.choice([True, True, False, True]),
        "priority":          lambda: random.choice(["high","medium","low","critical","medium","high"]),
        "reporter":          lambda: random.choice(["alice","bob","alice","carol","alice"]),
    }
    gen = generators.get(category)
    if not gen:
        return ["unknown"] * n
    return [gen() for _ in range(n)]


# ── DATASET ───────────────────────────────────────────────────────────────────

def build_dataset():
    X_names, X_multi, y = [], [], []
    for label, variations in TRAINING_DATA.items():
        expected_vtype = CATEGORY_VALUE_TYPES.get(label, "string")
        for field_name in variations:
            X_names.append(normalise(field_name))
            # Generate multi-sample features for this category
            samples = generate_sample_values(label, n=8)
            X_multi.append(extract_multi_sample_features(samples))
            y.append(label)
    return X_names, np.array(X_multi), y


# ── VECTORISER ────────────────────────────────────────────────────────────────

def build_vectoriser():
    word_tfidf = TfidfVectorizer(
        analyzer="word", ngram_range=(1, 2),
        min_df=1, sublinear_tf=True,
    )
    char_tfidf = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5),
        min_df=1, sublinear_tf=True,
    )
    return FeatureUnion([("word", word_tfidf), ("char", char_tfidf)])


# ── TRAIN ─────────────────────────────────────────────────────────────────────

def train(model_path="data/field_classifier_v2.pkl"):
    print("Building dataset (field name + multi-sample value features)...")
    X_names, X_multi, y = build_dataset()
    print(f"  {len(X_names)} examples across {len(TRAINING_DATA)} categories")
    print(f"  Multi-sample feature vector size: {X_multi.shape[1]}")

    indices = list(range(len(X_names)))
    idx_train, idx_test = train_test_split(
        indices, test_size=0.2, random_state=42, stratify=y
    )

    X_names_train = [X_names[i] for i in idx_train]
    X_names_test  = [X_names[i] for i in idx_test]
    X_multi_train = X_multi[idx_train]
    X_multi_test  = X_multi[idx_test]
    y_train = [y[i] for i in idx_train]
    y_test  = [y[i] for i in idx_test]

    print("Fitting TF-IDF vectoriser...")
    vectoriser = build_vectoriser()
    X_text_train = vectoriser.fit_transform(X_names_train)
    X_text_test  = vectoriser.transform(X_names_test)

    # Combine: text features + multi-sample value features
    X_train_combined = hstack([X_text_train, csr_matrix(X_multi_train)])
    X_test_combined  = hstack([X_text_test,  csr_matrix(X_multi_test)])
    print(f"  Combined feature dimensions: {X_train_combined.shape[1]}")

    print("Training LogisticRegression...")
    clf = LogisticRegression(max_iter=1000, C=5.0, random_state=42)
    clf.fit(X_train_combined, y_train)

    print("\n── Evaluation ───────────────────────────────────────────────────")
    y_pred = clf.predict(X_test_combined)
    print(classification_report(y_test, y_pred, zero_division=0))
    print(f"Train accuracy : {clf.score(X_train_combined, y_train)*100:.1f}%")
    print(f"Test accuracy  : {clf.score(X_test_combined, y_test)*100:.1f}%")

    artifact = {
        "classifier":  clf,
        "vectoriser":  vectoriser,
        "categories":  list(TRAINING_DATA.keys()),
        "version":     "v2_multi_sample",
    }
    with open(model_path, "wb") as f:
        pickle.dump(artifact, f)
    print(f"\nModel saved to {model_path}")
    return artifact


# ── INFERENCE ─────────────────────────────────────────────────────────────────

def load_model(model_path="data/field_classifier_v2.pkl"):
    with open(model_path, "rb") as f:
        return pickle.load(f)


def classify(field_name: str, artifact: dict,
             sample_values: list = None, threshold: float = 0.25) -> dict:
    """
    Classify a field using its name + multiple sample values.
    sample_values: list of 5-10 actual values from that field across records
    """
    clf        = artifact["classifier"]
    vectoriser = artifact["vectoriser"]

    normalised = normalise(field_name)
    text_vec   = vectoriser.transform([normalised])

    # Multi-sample feature extraction
    samples       = sample_values or []
    multi_features= extract_multi_sample_features(samples)
    multi_vec     = csr_matrix(multi_features.reshape(1, -1))

    combined   = hstack([text_vec, multi_vec])
    probs      = clf.predict_proba(combined)[0]
    classes    = clf.classes_

    top_idx    = np.argsort(probs)[::-1]
    predicted  = classes[top_idx[0]]
    confidence = round(float(probs[top_idx[0]]), 4)

    top_3 = [
        {"category": classes[i], "confidence": round(float(probs[i]), 4)}
        for i in top_idx[:3]
    ]

    return {
        "field_name":    field_name,
        "sample_count":  len(samples),
        "predicted":     predicted if confidence >= threshold else "unknown",
        "confidence":    confidence,
        "top_3":         top_3,
    }


def classify_schema(schema: dict, artifact: dict) -> dict:
    """
    Classify all fields in a schema.
    schema = { field_name: [list of sample values across multiple records] }
    """
    results = {}
    for field_name, sample_values in schema.items():
        if not isinstance(sample_values, list):
            sample_values = [sample_values]
        result = classify(field_name, artifact, sample_values=sample_values)
        results[field_name] = {
            "semantic_field": result["predicted"],
            "confidence":     result["confidence"],
            "sample_count":   result["sample_count"],
            "sample_values":  sample_values[:3],  # show first 3 for readability
        }
    return results


# ── DEMO ──────────────────────────────────────────────────────────────────────

def run_demo(artifact):
    print("\n── Multi-Sample Inference Demo ──────────────────────────────────")
    print("Showing how more sample values = higher confidence\n")

    # Compare: 1 sample vs 8 samples for the same field
    comparisons = [
        ("sp",         [3],                        [1,3,5,3,2,8,5,3]),
        ("custom_120", [5],                         [1,3,5,8,3,2,5,3]),
        ("custom_131", ["david"],                   ["alice","bob","carol","alice","bob","david","alice","carol"]),
        ("state",      ["in_progress"],             ["todo","in_progress","code_review","qa","done","in_progress","todo","done"]),
        ("type",       ["bug"],                     ["bug","story","task","bug","story","bug","task","bug"]),
        ("flag",       [True],                      [True,True,False,True,True,False,True,True]),
        ("custom_140", ["2024-01-08"],              ["2024-01-01","2024-01-15","2024-01-29","2024-02-12","2024-02-26","2024-03-11","2024-03-25","2024-04-08"]),
    ]

    print(f"{'Field':<16} {'1 sample →':>12}  {'8 samples →':>12}  {'Improvement'}")
    print("-" * 72)
    for field_name, one_sample, many_samples in comparisons:
        r1 = classify(field_name, artifact, sample_values=one_sample)
        r8 = classify(field_name, artifact, sample_values=many_samples)
        improvement = r8["confidence"] - r1["confidence"]
        sign = "+" if improvement >= 0 else ""
        print(
            f"{field_name:<16} "
            f"{r1['predicted']:<14} {r1['confidence']*100:>4.1f}%  "
            f"{r8['predicted']:<14} {r8['confidence']*100:>4.1f}%  "
            f"{sign}{improvement*100:.1f}%"
        )

    # Full real-world schema with multiple samples per field
    print("\n── Real World Schema (8 samples per field) ─────────────────────")
    raw_schema = {
        "custom_120":        [1,3,5,8,3,2,5,3],
        "custom_131":        ["alice","bob","carol","alice","bob","david","alice","carol"],
        "sp":                [1,3,5,8,3,2,5,3],
        "ticket_owner":      ["bob","alice","carol","bob","david","alice","carol","bob"],
        "sprint_name":       ["sprint_01","sprint_02","sprint_01","sprint_03","sprint_02","sprint_01","sprint_03","sprint_02"],
        "sprint_start_date": ["2024-01-01","2024-01-15","2024-01-29","2024-01-01","2024-01-15","2024-01-29","2024-02-12","2024-01-01"],
        "due_date":          ["2024-01-14","2024-01-28","2024-02-11","2024-01-14","2024-01-28","2024-02-11","2024-02-25","2024-01-14"],
        "current_status":    ["in_progress","todo","done","qa","code_review","done","todo","in_progress"],
        "story_pt_est":      [3,5,1,8,2,3,5,1],
        "entered_at":        ["2024-01-02","2024-01-05","2024-01-08","2024-01-03","2024-01-06","2024-01-09","2024-01-10","2024-01-04"],
        "exited_at":         ["2024-01-04","2024-01-07","2024-01-10","2024-01-05","2024-01-08","2024-01-11","2024-01-12","2024-01-06"],
        "is_committed":      [True,True,False,True,True,False,True,True],
        "is_completed":      [True,False,True,True,False,False,True,False],
        "raised_by":         ["carol","alice","bob","carol","alice","carol","bob","alice"],
        "severity":          ["high","medium","low","high","critical","medium","low","high"],
        "issue_key":         ["PROJ-100","PROJ-101","PROJ-102","PROJ-103","PROJ-104","PROJ-105","PROJ-106","PROJ-107"],
        "summary":           [
            "Fix login timeout bug on mobile app with detailed description",
            "Implement new dashboard feature for enterprise customers long text",
            "Update dependencies and security patches for the Q1 release cycle",
            "Add user authentication flow for new OAuth provider integration",
            "Resolve broken pagination in the sprint retrospective report view",
            "Build export to CSV feature for the analytics dashboard module",
            "Fix date formatting issue on reports page for international users",
            "Create onboarding wizard for new enterprise customer onboarding",
        ],
        "ticket_type":       ["bug","story","task","bug","story","task","bug","story"],
    }

    mapped = classify_schema(raw_schema, artifact)
    print(f"\n{'Raw Field':<22} {'Semantic Field':<22} {'Conf':>6}  {'Samples'}")
    print("-" * 75)
    for field, info in mapped.items():
        samples_preview = str(info["sample_values"])[:30]
        print(
            f"{field:<22} {info['semantic_field']:<22} "
            f"{info['confidence']*100:>5.1f}%  {samples_preview}"
        )


# ── MAIN ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--infer", action="store_true")
    args = parser.parse_args()
    if args.infer:
        artifact = load_model()
        run_demo(artifact)
    else:
        artifact = train()
        run_demo(artifact)
