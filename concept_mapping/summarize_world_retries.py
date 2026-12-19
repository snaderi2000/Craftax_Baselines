"""Summarize matched stochastic retries of the 20.15B death-cost policies."""
import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path
from statistics import mean

POLICIES = ("death4", "death2")
COHORTS = ("miss", "win")
REPEATS = 16


def flag(text):
    if text in ("True", "1", "true"):
        return True
    if text in ("False", "0", "false"):
        return False
    raise ValueError(f"Invalid boolean {text!r}")


def read_trials(directory, study):
    originals = {}
    for policy in POLICIES:
        path = study / policy / "gru/evaluation_wallclock_t1p0/episodes.csv"
        with path.open() as fp:
            originals[policy] = {int(r["episode"]): r for r in csv.DictReader(fp)}
        if len(originals[policy]) != 1024:
            raise ValueError(f"Incomplete original panel for {policy}")
    masks = {i: flag(r["all_22"]) for i, r in originals["death4"].items()}
    data = {}
    paths = sorted(directory.glob("*-shard*.csv"))
    for path in paths:
        with path.open() as fp:
            for r in csv.DictReader(fp):
                policy, i, k = r["policy"], int(r["world_id"]), int(r["repeat"])
                if r["cohort"] != ("win" if masks[i] else "miss"):
                    raise ValueError(f"Incorrect original stratum for world {i}")
                key = (policy, i, k)
                if key in data:
                    raise ValueError(f"Duplicate {key}")
                r["win"] = flag(r["all_22"])
                r["timed_out"] = flag(r["timeout"])
                r["length"] = int(r["length"])
                r["missing_names"] = [s for s in r["missing"].split(";") if s]
                if r["win"] != (len(r["missing_names"]) == 0):
                    raise ValueError(f"all_22 and missing achievements disagree: {key}")
                data[key] = r
    ids = sorted({i for _, i, _ in data})
    cohorts = {c: [i for i in ids if ("win" if masks[i] else "miss") == c] for c in COHORTS}
    if set(cohorts["miss"]) != {i for i, won in masks.items() if not won} or len(cohorts["win"]) != 39:
        raise ValueError("Expected all 39 original misses and 39 sampled wins")
    expected = {(p, i, k) for p in POLICIES for i in ids for k in range(REPEATS + 1)}
    if data.keys() != expected:
        raise ValueError(f"Incomplete audit: {len(expected - data.keys())} missing, {len(data.keys() - expected)} unexpected")
    for p in POLICIES:
        for i in ids:
            r, old = data[p, i, 0], originals[p][i]
            fields = (r["win"] == flag(old["all_22"]), r["timed_out"] == flag(old["timeout"]),
                      r["length"] == int(old["length"]), flag(r["lava"]) == flag(old["lava"]))
            old_achievements = list(old)[list(old).index("collect_wood"):]
            missing = {name for name in old_achievements if old[name] == "0"}
            if not all(fields) or missing != set(r["missing_names"]):
                raise ValueError(f"Original trajectory checks failed for {p}, world {i}")
    return data, cohorts


def tally(rows):
    failures = [r for r in rows if not r["win"]]
    timeouts = [r for r in failures if r["timed_out"]]
    deaths = [r for r in failures if not r["timed_out"]]
    early = [r for r in deaths if r["length"] < 1500]
    thirsty = [r for r in deaths if r["cause"] == "thirst"]
    counts = lambda group: dict(Counter(r["cause"] for r in group).most_common())
    missing = lambda group: dict(Counter(a for r in group for a in r["missing_names"]).most_common())
    return dict(games=len(rows), wins=len(rows)-len(failures), prewin_deaths=len(deaths), early_deaths=len(early),
                failed_timeouts=len(timeouts), death_causes=counts(deaths), early_death_causes=counts(early),
                terminal_damage_sources=dict(Counter(r["damage_source"] for r in deaths).most_common()),
                zero_drink_at_death=sum(int(r["drink"]) == 0 for r in deaths),
                sleep_hits_at_death=sum(flag(r["sleep_hit"]) for r in deaths),
                pure_thirst_had_drunk_earlier=sum(int(r["first_drink_step"]) > 0 for r in thirsty),
                pure_thirst_ended_adjacent_to_water=sum(int(r["terminal_water_manhattan"]) == 1 for r in thirsty),
                missing_in_failures=missing(failures), missing_in_timeouts=missing(timeouts))


def bootstrap(values, rng, samples=10000):
    # One observation is one map's mean (or paired difference) across its 16 retries.
    draws = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(samples))
    return [round(draws[int(samples * f)], 3) for f in (0.025, 0.975)]


def analyze(data, cohorts):
    result, worlds = {}, []
    for cohort, ids in cohorts.items():
        stats = {}
        for p in POLICIES:
            trials = [data[p, i, k] for i in ids for k in range(1, REPEATS+1)]
            stats[p] = tally(trials)
            stats[p]["original"] = tally([data[p, i, 0] for i in ids])
        by_world = []
        for i in ids:
            row = {"world_id": i, "original_death4_outcome": cohort}
            for p in POLICIES:
                original = data[p, i, 0]
                rs = [data[p, i, k] for k in range(1, REPEATS+1)]
                t = tally(rs)
                row.update({f"{p}_original_win": int(original["win"]), f"{p}_original_length": original["length"],
                            f"{p}_original_cause": original["cause"], f"{p}_wins": t["wins"],
                            f"{p}_prewin_deaths": t["prewin_deaths"], f"{p}_early_deaths": t["early_deaths"],
                            f"{p}_failed_timeouts": t["failed_timeouts"],
                            f"{p}_death_causes": json.dumps(t["death_causes"], sort_keys=True)})
            worlds.append(row)
            by_world.append(row)
        for p in POLICIES:
            wins = [w[f"{p}_wins"] for w in by_world]
            stats[p]["maps_by_fresh_wins_out_of_16"] = dict(sorted(Counter(wins).items()))
            stats[p]["win_percentage_world_bootstrap_ci95"] = bootstrap([100*n/REPEATS for n in wins], random.Random(1047))
        paired = Counter()
        for i in ids:
            for k in range(1, REPEATS+1):
                a, b = data["death4", i, k]["win"], data["death2", i, k]["win"]
                paired["both_win" if a and b else "death4_only" if a else "death2_only" if b else "both_fail"] += 1
        differences = [100*(w["death4_wins"]-w["death2_wins"])/REPEATS for w in by_world]
        stats["paired"] = {**paired, "death4_minus_death2_pp": mean(differences),
                           "world_bootstrap_ci95_pp": bootstrap(differences, random.Random(3011))}
        result[cohort] = stats
    failures = {}
    for c in COHORTS:
        failures[c] = [100 * (1 - w["death4_wins"]/REPEATS)
                       for w in worlds if w["original_death4_outcome"] == c]
    miss, win = failures["miss"], failures["win"]
    rng = random.Random(7881)
    gaps = sorted((sum(rng.choices(miss, k=len(miss))) - sum(rng.choices(win, k=len(win)))) / len(miss)
                  for _ in range(10000))
    result["death4_recurrence"] = dict(
        failure_risk_excess_on_original_misses_pp=mean(miss)-mean(win),
        world_bootstrap_ci95_pp=[gaps[250], gaps[9750]],
        panel_weighted_retry_failure_estimate_pct=(39*mean(miss) + 985*mean(win))/1024)
    return result, worlds


def render(result, worlds):
    recovered = sum(1 for w in worlds if w["original_death4_outcome"] == "miss" and w["death4_wins"] > 0)
    lines = ["# How often do the same worlds defeat the 20.15B trail policies?", "",
             f"Death4 won 985/1,024 games on the original attempt (96.19%). It subsequently won {recovered}/39 of its missed maps at least once. Across the original games and retries, the same frozen policy has demonstrated wins on {985+recovered:,}/1,024 maps.", "",
             "Both frozen policies played 16 fresh games on each of 78 maps at T = 1. The maps comprise every death4 miss on the original 1,024-world panel and 39 sampled death4 wins. Repeats pair the random streams across policies. Each game starts from the original reset. A win requires all 22 achievements within 10,000 steps.", "",
             "| Original death4 result | Policy | Fresh wins / 624 | Win rate (world-bootstrap 95% interval) | Pre-win deaths (early) | Failed timeouts |",
             "|---|---|---:|---:|---:|---:|"]
    for cohort in COHORTS:
        stats = result[cohort]
        for p in POLICIES:
            t = stats[p]
            lo, hi = t["win_percentage_world_bootstrap_ci95"]
            lines.append(f"| {cohort} | {p} | {t['wins']} / {t['games']} | {100*t['wins']/t['games']:.2f}% ({lo:.1f}–{hi:.1f}%) | {t['prewin_deaths']} ({t['early_deaths']}) | {t['failed_timeouts']} |")
    lines += ["", "## Recurrence", ""]
    gap = result["death4_recurrence"]
    lo, hi = gap["world_bootstrap_ci95_pp"]
    lines.append(f"Death4’s repeat failure rate on its original misses minus its repeat failure rate on its original wins was {gap['failure_risk_excess_on_original_misses_pp']:+.2f} percentage points (95% world-bootstrap interval {lo:+.2f} to {hi:+.2f}).")
    lines.append("")
    for cohort in COHORTS:
        stats = result[cohort]
        counts = stats["death4"]["maps_by_fresh_wins_out_of_16"]
        labels = "original misses" if cohort == "miss" else "sampled wins"
        lines.append(f"- Of the 39 {labels}, death4 won all 16 retries on {counts.get(16, 0)} maps. It won at least once on {39-counts.get(0, 0)} and lost at least half the retries on {sum(v for k, v in counts.items() if k <= 8)}.")
        top = sorted((w for w in worlds if w["original_death4_outcome"] == cohort),
                     key=lambda w: (w["death4_wins"], w["world_id"]))[:3]
        top_failures = sum(REPEATS - w["death4_wins"] for w in top)
        failures = stats["death4"]["games"] - stats["death4"]["wins"]
        lines.append(f"- The three {labels} with the most repeat failures accounted for {top_failures}/{failures} failed retries. Their world IDs were " + ", ".join(str(w["world_id"]) for w in top) + ".")
        pair = stats["paired"]
        lo, hi = pair["world_bootstrap_ci95_pp"]
        lines.append(f"- On these {labels}, death4 won {pair.get('death4_only', 0)} paired games that death2 lost, while death2 won {pair.get('death2_only', 0)} that death4 lost. The difference was {pair['death4_minus_death2_pp']:+.2f} percentage points (95% interval {lo:+.2f} to {hi:+.2f}).")
    lines += ["", "## What ended the games?", ""]
    items = [("Original 39 misses", result["miss"]["death4"]["original"]), ("Retries of original misses", result["miss"]["death4"]),
             ("Retries of sampled wins", result["win"]["death4"])]
    for label, t in items:
        summary = ", ".join(f"{cause} {n}" for cause, n in t["death_causes"].items()) or "none"
        early = ", ".join(f"{cause} {n}" for cause, n in t["early_death_causes"].items()) or "none"
        missing = ", ".join(f"{a} {n}" for a, n in t["missing_in_timeouts"].items()) or "none"
        lines.append(f"- **{label}, death4.** Of {t['prewin_deaths']} deaths before all 22, {t['early_deaths']} occurred before step 1,500. Terminal classifications across deaths were {summary}. For early deaths they were {early}. The drink meter was empty at {t['zero_drink_at_death']} deaths. Of {t['death_causes'].get('thirst', 0)} pure-thirst deaths, {t['pure_thirst_had_drunk_earlier']} had already earned the drink achievement and {t['pure_thirst_ended_adjacent_to_water']} ended one tile from water. Across {t['failed_timeouts']} failed timeouts, the missing achievements were {missing}.")
    worst = sorted(worlds, key=lambda w: (w["death4_wins"], w["world_id"]))[:5]
    old = result["miss"]["death4"]["original"]
    new = result["miss"]["death4"]
    combat_deaths = old["prewin_deaths"] - old["terminal_damage_sources"]["deprivation"]
    deprivation = new["terminal_damage_sources"]["deprivation"]
    by_id = {w["world_id"]: w for w in worlds}
    examples = [f"World 202 ended at step {by_id[202]['death4_original_length']} from an arrow on the original attempt, then won {by_id[202]['death4_wins']}/16 retries.",
                f"World 275 recorded {by_id[275]['death4_prewin_deaths']} pre-win deaths on retry, all from depletion. World 845 recorded {by_id[845]['death4_failed_timeouts']} failed retries, all reaching the time limit with diamond alone missing."]
    lines += ["", f"The final blow in the original losses came from a mob in {combat_deaths} games. In {old['sleep_hits_at_death']} of these the agent was asleep when struck. Across retries on those maps, deprivation delivered the final damage in {deprivation}/{new['prewin_deaths']} pre-win deaths and a mob delivered it in the remaining {new['prewin_deaths']-deprivation}.",
              "", " ".join(examples)]
    lines += ["", "The five maps with the fewest death4 wins were " + ", ".join(f"{w['world_id']} ({w['death4_wins']}/16)" for w in worst) + ".",
              "", "## Interpreting the comparison", "",
              "Success on a fresh retry demonstrates that the policy can win that map. Losses on the same maps measure sensitivity to action sampling and simulator randomness together. The classification uses terminal telemetry. It can identify depletion or combat near death, but assigning blame to a particular earlier decision requires a different intervention.",
              "", "The 39 misses were selected by one death4 game. A later win on those maps is an independent retry, not evidence that training improved. The two strata have equal audit sizes and very different prevalence on the original panel (39 misses, 985 wins). Read their results separately. Percentile intervals resample maps within each stratum 10,000 times, keeping the 16 paired trials together. Evaluation uses one training seed and finite repeats per map.",
              "", "[Per-world retry counts](worlds.csv) · [Full counts and paired intervals](summary.json)"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Audit directory containing policy-shard*.csv")
    parser.add_argument("--study", type=Path, default=Path(__file__).resolve().parent / "runs/v3_trail_19p15b_death2_vs_death4_1b")
    args = parser.parse_args()
    data, cohorts = read_trials(args.directory, args.study)
    result, worlds = analyze(data, cohorts)
    with (args.directory/"worlds.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(worlds[0]))
        writer.writeheader()
        writer.writerows(worlds)
    (args.directory/"summary.json").write_text(json.dumps(result, indent=2)+"\n")
    (args.directory/"results.md").write_text(render(result, worlds))


if __name__ == "__main__":
    main()
