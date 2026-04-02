from metrics import extract_trajectory_stats


def _normalize(x: float, min_val: float, max_val: float) -> float:
    """Clamp x to [0,1] after normalizing between min and max."""
    return max(0.0, min(1.0, (x - min_val) / (max_val - min_val + 1e-8)))


def grade_task1(trajectory) -> float:
    """
    Task 1 — Basic inquiry handling.
    Rewards clean, short, respectful conversations.
    Penalizes churn, spam, broken obligations.
    """
    s = extract_trajectory_stats(trajectory)
    score = 0.0

    # Primary: outcome (40%)
    if s["final_outcome"] == "converted":
        score += 0.40
    elif s["final_outcome"] == "unresolved":
        score += 0.15   # soft close is ok if handled well
    elif s["final_outcome"] == "escalated":
        score += 0.10
    else:  # churned
        score += 0.0

    # Satisfaction (20%)
    score += 0.20 * s["final_satisfaction"]

    # Low annoyance (20%)
    score += 0.20 * (1.0 - s["final_annoyance"])

    # Obligation hygiene (10%)
    score -= 0.10 * s["num_obligations_expired"]

    # Episode length penalty — ideal is under 10 steps (10%)
    length_penalty = _normalize(s["episode_length"], 10, 20)
    score -= 0.10 * length_penalty

    # Escalation penalty for simple task
    score -= 0.05 * s["num_escalations"]

    return max(0.0, min(1.0, score))


def grade_task2(trajectory) -> float:
    """
    Task 2 — Multi-step sales conversation.
    Rewards proper qualification, objection handling, conversion.
    Values obligation completion. Penalizes excessive cost.
    """
    s = extract_trajectory_stats(trajectory)
    score = 0.0

    # Primary: outcome (45%)
    if s["final_outcome"] == "converted":
        score += 0.45
    elif s["final_outcome"] == "unresolved":
        score += 0.20
    elif s["final_outcome"] == "escalated":
        score += 0.15
    else:  # churned
        score += 0.0

    # Satisfaction (20%)
    score += 0.20 * s["final_satisfaction"]

    # Low annoyance (10%)
    score += 0.10 * (1.0 - s["final_annoyance"])

    # Obligation completion rate (10%)
    if s["num_obligations_created"] > 0:
        completion_rate = s["num_obligations_completed"] / s["num_obligations_created"]
        score += 0.10 * completion_rate
    else:
        score += 0.05  # no obligations created = neutral

    # Expired obligations penalty
    score -= 0.08 * s["num_obligations_expired"]

    # Cost efficiency (10%)
    cost_penalty = _normalize(s["total_cost_to_business"], 0, 15)
    score -= 0.10 * cost_penalty

    # Escalation penalty
    score -= 0.05 * s["num_escalations"]

    return max(0.0, min(1.0, score))


def grade_task3(trajectory) -> float:
    """
    Task 3 — Dynamic user behavior adaptation.
    Rewards robust performance across user types.
    Heavily penalizes spam, obligation misses, and excessive cost.
    """
    s = extract_trajectory_stats(trajectory)
    score = 0.0

    # Primary: outcome (35%)
    if s["final_outcome"] == "converted":
        score += 0.35
    elif s["final_outcome"] == "unresolved":
        score += 0.15
    elif s["final_outcome"] == "escalated":
        score += 0.10
    else:  # churned
        score += 0.0

    # Satisfaction (20%)
    score += 0.20 * s["final_satisfaction"]

    # Low annoyance (20%) — weighted more heavily in Task 3
    score += 0.20 * (1.0 - s["final_annoyance"])

    # Obligation hygiene (15%) — critical in Task 3
    if s["num_obligations_created"] > 0:
        completion_rate = s["num_obligations_completed"] / s["num_obligations_created"]
        score += 0.10 * completion_rate
    score -= 0.15 * s["num_obligations_expired"]

    # Cost control (10%)
    cost_penalty = _normalize(s["total_cost_to_business"], 0, 20)
    score -= 0.10 * cost_penalty

    # Escalation — small penalty unless it's clearly needed
    score -= 0.05 * max(0, s["num_escalations"] - 1)

    return max(0.0, min(1.0, score))