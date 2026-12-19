"""Translate native fresh-EPO study records into scalar chart metrics."""


def _episode_metrics(prefix, episodes, wins, achievements):
    result = {f"{prefix}/episodes": episodes, f"{prefix}/wins": wins}
    if episodes:
        result[f"{prefix}/all_22_pct"] = 100 * wins / episodes
        result[f"{prefix}/mean_achievements"] = achievements / episodes
    return result


def training_metrics(row):
    """Summarize episodes that ended in one logging interval, weighted by count."""
    if "episodes" not in row:
        return {}
    episodes, wins, achievements = (row[k] for k in ("episodes", "wins", "achievement_sums"))
    metrics = {"env_steps": row["steps"]}
    metrics.update(_episode_metrics("training", sum(episodes), sum(wins), sum(achievements)))
    metrics.update(_episode_metrics("master", episodes[0], wins[0], achievements[0]))
    if row["arm"] == "epo":
        metrics.update(_episode_metrics("followers", sum(episodes[1:]), sum(wins[1:]), sum(achievements[1:])))
    for group, keys in (
        ("optimizer", ("loss", "actor_loss", "value_loss", "entropy", "master_follower_loss",
                       "mean_capped_importance_ratio", "follower_master_kl")),
        ("throughput", ("warm_sps", "segment_wall_sps", "update_sps")),
    ):
        for key in keys:
            if row.get(key) is not None:
                metrics[f"{group}/{key}"] = row[key]
    return metrics


def generation_metrics(record):
    """Report the completed generation's independent scoring cohort."""
    episodes, fitness = record["episodes"], record["fitness"]
    scores = [score for score, count in zip(fitness[1:], episodes[1:]) if count]
    result = {
        "env_steps": record["steps"],
        "evolution/completed_generations": record["generation"] + 1,
        "evolution/followers_scored": len(scores),
        "evolution/min_follower_episodes": min(episodes[1:]),
    }
    result.update(_episode_metrics("evolution/followers", sum(episodes[1:]),
                                   sum(record["wins"][1:]), sum(record["achievements"][1:])))
    if scores:
        result.update({"evolution/best_follower_fitness": max(scores),
                       "evolution/mean_follower_fitness": sum(scores) / len(scores)})
    if episodes[0]:
        result["evolution/master_fitness"] = fitness[0]
    for index, (count, score) in enumerate(zip(episodes[1:], fitness[1:]), start=1):
        if count:
            result[f"evolution/follower_{index}_fitness"] = score
    return result


def evaluation_metrics(summary, arm, phase):
    """Publish per-arm held-out outcomes and the paired EPO-minus-PPO win margin."""
    policy = summary["policies"][{"epo": "evo", "ppo": "control"}[arm]]
    prefix = f"evaluation/{phase}"
    worlds = summary["worlds"]
    result = {"env_steps": summary["training_steps"], f"{prefix}/worlds": worlds}
    for key, value in policy.items():
        result[f"{prefix}/{key}"] = value
        if worlds and isinstance(value, int) and key != "all_22":
            result[f"{prefix}/{key}_pct"] = 100 * value / worlds
    if arm == "epo":
        paired = summary["paired"]["all_22"]
        result[f"{prefix}/epo_minus_ppo_pp"] = paired["difference_pp"]
        low, high = paired["ci95_pp"]
        result[f"{prefix}/ci95_low_pp"] = low
        result[f"{prefix}/ci95_high_pp"] = high
        for key in ("evo_only", "control_only"):
            result[f"{prefix}/{key}_wins"] = paired[key]
    return result
