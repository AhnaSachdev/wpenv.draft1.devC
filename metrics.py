def extract_trajectory_stats(trajectory) -> dict:
    last_obs, last_action, last_reward, last_info = trajectory[-1]

    # Read from state_snapshot if available (Dev B provides this)
    snapshot = last_info.get("state_snapshot", {})

    # --- final outcome ---
    outcome_raw = snapshot.get("outcome") or last_info.get("outcome", "IN_PROGRESS")
    outcome_map = {
        "SALE":        "converted",
        "NO_SALE":     "unresolved",
        "ABANDONED":   "churned",
        "ESCALATED":   "escalated",
        "IN_PROGRESS": "unresolved",
    }
    final_outcome = outcome_map.get(outcome_raw, "unresolved")

    # --- satisfaction & annoyance (real values now, not approximated) ---
    if "satisfaction" in snapshot:
        final_satisfaction = float(snapshot["satisfaction"])
        final_annoyance    = float(snapshot["annoyance"])
    else:
        # fallback if Dev A hasn't added snapshot yet
        raw_sentiment      = last_obs.sentiment
        final_satisfaction = max(0.0, min(1.0, raw_sentiment / 2 + 0.5))
        final_annoyance    = max(0.0, min(1.0, (-raw_sentiment) / 2 + 0.5))

    # --- cost ---
    total_cost_to_business = float(
        snapshot.get("cost_to_business")
        or last_info.get("cost_to_business", 0.0)
    )

    # --- obligations: read from obligation_events across full trajectory ---
    num_obligations_created   = 0
    num_obligations_completed = 0
    num_obligations_expired   = 0

    for (_, _, _, info) in trajectory:
        for event in info.get("obligation_events", []):
            if event["type"] == "created":
                num_obligations_created += 1
            elif event["type"] == "completed":
                num_obligations_completed += 1
            elif event["type"] == "expired":
                num_obligations_expired += 1

    # fallback: read from last obs obligations if no events provided
    if num_obligations_created == 0:
        obligations = last_obs.obligations.obligations
        num_obligations_created   = len(obligations)
        num_obligations_completed = len([o for o in obligations if o.status == "FULFILLED"])
        num_obligations_expired   = len([o for o in obligations if o.status == "VIOLATED"])

    # --- escalations ---
    num_escalations = sum(
        1 for (_, action, _, _) in trajectory
        if action.action_type == "ESCALATE"
    )

    # --- episode length ---
    episode_length = len(trajectory)

    return {
        "final_outcome":             final_outcome,
        "final_satisfaction":        final_satisfaction,
        "final_annoyance":           final_annoyance,
        "num_obligations_created":   num_obligations_created,
        "num_obligations_completed": num_obligations_completed,
        "num_obligations_expired":   num_obligations_expired,
        "num_escalations":           num_escalations,
        "total_cost_to_business":    total_cost_to_business,
        "episode_length":            episode_length,
    }