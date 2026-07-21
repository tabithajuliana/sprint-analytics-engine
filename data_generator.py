import json
import random
from datetime import datetime, timedelta

# ── CONFIG ────────────────────────────────────────────────────────────────────
NUM_SPRINTS       = 12          # 3 months of 2-week sprints
ITEMS_PER_SPRINT  = (20, 30)    # min, max items per sprint
SPRINT_DURATION   = 14          # days
START_DATE        = datetime(2024, 1, 1)

ISSUE_TYPES       = ["story", "bug", "task"]
ISSUE_TYPE_WEIGHTS = [0.45, 0.35, 0.20]   # stories most common

STORY_POINTS      = [1, 2, 3, 5, 8, 13]
STORY_POINT_WEIGHTS = [0.10, 0.20, 0.30, 0.25, 0.10, 0.05]

ASSIGNEES         = ["alice", "bob", "carol", "david", "eve"]

# Average days spent in each state per issue type (realistic values)
# Format: { issue_type: { state: (min_days, max_days) } }
STATE_DURATIONS = {
    "story": {
        "todo":        (0.5, 2.0),
        "in_progress": (2.0, 6.0),
        "code_review": (1.0, 4.0),
        "qa":          (1.5, 5.0),
        "deployment":  (0.5, 1.5),
    },
    "bug": {
        "todo":        (0.5, 1.5),
        "in_progress": (1.0, 4.0),
        "code_review": (0.5, 3.0),
        "qa":          (1.0, 3.5),
        "deployment":  (0.5, 1.0),
    },
    "task": {
        "todo":        (0.5, 1.5),
        "in_progress": (1.0, 3.0),
        "code_review": (0.5, 2.0),
        "qa":          (0.5, 2.0),
        "deployment":  (0.5, 1.0),
    },
}

# ── ANOMALY CONFIG ────────────────────────────────────────────────────────────
# Inject intentional delays to test detection logic
# Some sprints will have QA delays, some will have code review delays
ANOMALY_SPRINTS_QA          = [3, 6, 9, 11]   # sprints where QA takes much longer
ANOMALY_SPRINTS_CODE_REVIEW = [2, 5, 8]        # sprints where code review is slow
ANOMALY_ASSIGNEE            = "bob"            # bob consistently has delays
ANOMALY_ASSIGNEE_SPRINTS    = [4, 5, 6, 7, 8]  # sprints where bob is overloaded

# ── HELPERS ───────────────────────────────────────────────────────────────────

def random_date_within(start, end):
    delta = end - start
    return start + timedelta(seconds=random.randint(0, int(delta.total_seconds())))

def build_states(issue_type, sprint_start, sprint_end, sprint_idx, assignee, delivered):
    """Build the states array for one issue with realistic durations."""
    states = []
    current_time = sprint_start + timedelta(hours=random.randint(0, 48))

    state_list = ["todo", "in_progress", "code_review", "qa", "deployment"]

    for state in state_list:
        min_d, max_d = STATE_DURATIONS[issue_type][state]

        # Inject anomalies
        if state == "qa" and sprint_idx in ANOMALY_SPRINTS_QA:
            max_d *= 2.5   # QA takes much longer this sprint
        if state == "code_review" and sprint_idx in ANOMALY_SPRINTS_CODE_REVIEW:
            max_d *= 2.0   # code review slow this sprint
        if assignee == ANOMALY_ASSIGNEE and sprint_idx in ANOMALY_ASSIGNEE_SPRINTS:
            max_d *= 1.8   # bob is overloaded

        duration = timedelta(days=random.uniform(min_d, max_d))
        entered  = current_time
        exited   = current_time + duration

        # If not delivered, issue stalls partway through — leave last state open
        if not delivered and state == "qa":
            states.append({
                "state":   state,
                "entered": entered.strftime("%Y-%m-%d"),
                "exited":  None
            })
            break

        states.append({
            "state":   state,
            "entered": entered.strftime("%Y-%m-%d"),
            "exited":  exited.strftime("%Y-%m-%d")
        })
        current_time = exited

    # Add done state if delivered
    if delivered:
        states.append({
            "state":   "done",
            "entered": current_time.strftime("%Y-%m-%d"),
            "exited":  None
        })

    return states


def generate_issue(issue_num, sprint_idx, sprint_id, sprint_start, sprint_end):
    """Generate a single issue record."""
    issue_type   = random.choices(ISSUE_TYPES, weights=ISSUE_TYPE_WEIGHTS)[0]
    story_points = random.choices(STORY_POINTS, weights=STORY_POINT_WEIGHTS)[0]
    assignee     = random.choice(ASSIGNEES)

    # Delivery rate: ~80% baseline, lower for large stories
    base_delivery_rate = 0.80
    if story_points >= 8:
        base_delivery_rate = 0.55
    elif story_points >= 5:
        base_delivery_rate = 0.70

    committed = True
    delivered = random.random() < base_delivery_rate

    states = build_states(
        issue_type, sprint_start, sprint_end,
        sprint_idx, assignee, delivered
    )

    return {
        "issue_id":     f"PROJ-{issue_num:03d}",
        "title":        generate_title(issue_type),
        "type":         issue_type,
        "story_points": story_points,
        "assignee":     assignee,
        "sprint_id":    sprint_id,
        "sprint_start": sprint_start.strftime("%Y-%m-%d"),
        "sprint_end":   sprint_end.strftime("%Y-%m-%d"),
        "committed":    committed,
        "delivered":    delivered,
        "states":       states
    }


def generate_title(issue_type):
    """Generate a realistic sounding issue title."""
    story_titles = [
        "Add user authentication flow",
        "Build dashboard overview page",
        "Implement export to CSV feature",
        "Create onboarding wizard",
        "Add team settings panel",
        "Integrate Slack notifications",
        "Build sprint summary view",
        "Add role-based permissions",
        "Implement search functionality",
        "Create API rate limiting",
    ]
    bug_titles = [
        "Fix login timeout issue",
        "Resolve broken pagination",
        "Fix date formatting on reports",
        "Resolve null pointer on assignee field",
        "Fix duplicate notifications bug",
        "Resolve sprint dates overlap",
        "Fix broken CSV export",
        "Resolve incorrect story point totals",
        "Fix missing state transitions",
        "Resolve timezone mismatch on timestamps",
    ]
    task_titles = [
        "Update dependencies to latest versions",
        "Write unit tests for baseline engine",
        "Set up staging environment",
        "Document API endpoints",
        "Clean up legacy data migration scripts",
        "Review and update error logging",
        "Configure CI/CD pipeline",
        "Audit database indexes",
    ]
    if issue_type == "story":
        return random.choice(story_titles)
    elif issue_type == "bug":
        return random.choice(bug_titles)
    else:
        return random.choice(task_titles)


# ── MAIN GENERATOR ────────────────────────────────────────────────────────────

def generate_sprint_data():
    all_issues = []
    issue_counter = 100  # start issue IDs at PROJ-100

    for sprint_idx in range(NUM_SPRINTS):
        sprint_start = START_DATE + timedelta(days=sprint_idx * SPRINT_DURATION)
        sprint_end   = sprint_start + timedelta(days=SPRINT_DURATION)
        sprint_id    = f"sprint_{sprint_idx + 1:02d}"
        num_items    = random.randint(*ITEMS_PER_SPRINT)

        for _ in range(num_items):
            issue = generate_issue(
                issue_counter, sprint_idx,
                sprint_id, sprint_start, sprint_end
            )
            all_issues.append(issue)
            issue_counter += 1

    return all_issues


if __name__ == "__main__":
    print("Generating sprint data...")
    data = generate_sprint_data()

    # Save to data folder
    output_path = "data/sprint_data.json"
    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)

    # Print summary
    from collections import Counter
    sprints  = Counter(i["sprint_id"] for i in data)
    types    = Counter(i["type"] for i in data)
    delivered = sum(1 for i in data if i["delivered"])

    print(f"\nDone. Generated {len(data)} issues across {len(sprints)} sprints.")
    print(f"\nBreakdown by type:")
    for t, count in types.items():
        print(f"  {t}: {count}")
    print(f"\nOverall delivery rate: {delivered}/{len(data)} ({delivered/len(data)*100:.1f}%)")
    print(f"\nSaved to: {output_path}")
