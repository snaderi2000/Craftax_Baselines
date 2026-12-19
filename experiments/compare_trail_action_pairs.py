"""Compare exhaustive two-action prefixes with matched five-step frozen searches."""
import json
from statistics import median

from compare_trail_oracle_horizons import OUT, compare, load


def main():
    setups = [("control",128),("search5",64),("search5_greedy",256),("search5_pairs",64)]
    arms = {}
    configs = set()
    for name, width in setups:
        arms[name], cfg = load(name,width)
        configs.add(cfg)
    assert len(configs)==1
    assert len({(r["key0"],r["key1"]) for r in arms["control"].values()})==256
    for i in range(256):
        assert len({(arm[i]["key0"],arm[i]["key1"]) for arm in arms.values()})==1
    for mode in ("search5_greedy","search5_pairs"):
        size=64 if mode=="search5_pairs" else 256
        meta=json.loads((OUT/f"{mode}_0_{size}/summary.json").read_text())
        assert meta["search_horizon"]==5 and meta["greedy_continuation"] and meta["key_aware"]
        assert meta["enumerated_action_depth"]==(2 if mode=="search5_pairs" else 1)
    control=arms["control"]
    stats={}
    for name,arm in arms.items():
        won=[r for r in arm.values() if r["all22"]]
        stats[name]=dict(wins=len(won),retained=sum(control[r["episode"]]["all22"] for r in won),
                         rescued=sum(not control[r["episode"]]["all22"] for r in won),
                         deaths=sum(r["died"] and not r["all22"] for r in arm.values()),
                         timeouts=sum(not r["died"] and not r["all22"] for r in arm.values()),
                         steps=sum(r["steps"] for r in arm.values()),overrides=sum(r["overrides"] for r in arm.values()),
                         median_steps_to_win=median(r["steps"] for r in won) if won else None)
    pairs={name:compare(arm,arms["search5_pairs"]) for name,arm in arms.items() if name!="search5_pairs"}
    report=dict(arms=stats,action_pairs_against=pairs)
    (OUT/"paired_action_pairs.json").write_text(json.dumps(report,indent=2)+"\n")
    labels={"control":"Policy alone","search5":"One exhaustive move, sampled continuation",
            "search5_greedy":"One exhaustive move, greedy continuation",
            "search5_pairs":"Two exhaustive moves, greedy continuation"}
    lines=["# Exhaustive two-move prefixes in five-step Craftax search","",
           "Each model played the same 256 worlds with the same 30.35B checkpoint and seed. The first two choices in the new search span the Cartesian product of the 17 legal action IDs, including ineffective actions. On each of the 289 branches the frozen policy then uses its most probable action on each of three successive observations. Each branch carries its own trail and recurrent memory. The score is cumulative newly unlocked achievements minus four for death before all 22. Branch scoring ends at death, timeout or completion. No critic or weight updates are used.","",
           "Each first action receives the best score over its 17 second actions. The planner keeps the original temperature-1 policy proposal if it ties for best; otherwise it samples among maximizing first actions according to policy logits. It executes one real action and plans again. Search uses the true upcoming environment draws, shared across candidates at each depth.","",
           "| Decision rule | All 22 | Retained of 246 wins | Rescued of 10 failures | Deaths | Unsolved timeouts | Overrides |",
           "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name,s in stats.items():
        lines.append(f"| {labels[name]} | {s['wins']}/256 ({100*s['wins']/256:.2f}%) | {s['retained']} | {s['rescued']} | {s['deaths']} | {s['timeouts']} | {s['overrides']:,}/{s['steps']:,} ({100*s['overrides']/s['steps']:.2f}%) |")
    lines.extend(["","## Paired outcomes",""])
    for name,pair in pairs.items():
        lines.append(f"- Against {labels[name].lower()}, the new planner won {len(pair['gain'])} previously lost worlds and lost {len(pair['loss'])} previously won worlds ({pair['pp']:+.2f} percentage points, exact two-sided McNemar p = {pair['exact_mcnemar_p']:.4g}).")
    lines.extend(["","With first-step prefixes shared, this evaluates 17 + 289 + 3 × 289 = 1,173 simulated transitions per live decision, versus 85 for the one-exhaustive-move comparator. Actual device work also includes inactive lanes. Every executed first move was checked against the real engine for achievement bits, terminal status and death. The one-exhaustive-move greedy control isolates the change in branching depth; results apply to this one panel and frozen checkpoint.","",
                  "## Reproduction","","From the repository root, select an available GPU and use the same Craftax Python environment as the checkpoint. Shard execution order does not affect world keys.","",
                  "```sh","py=/tmp/craftax-sps-venv/bin/python","export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false",
                  "for start in 0 64 128 192; do","  $py experiments/evaluate_trail_oracle_pilot.py search5_pairs \"$start\" 64 --batch 4","done",
                  "$py experiments/evaluate_trail_oracle_pilot.py search5_greedy 0 256 --batch 4",
                  "$py experiments/compare_trail_action_pairs.py","```","",
                  "[World-level paired outcomes](paired_action_pairs.json) · [Evaluator](../../../experiments/evaluate_trail_oracle_pilot.py)"])
    (OUT/"ACTION_PAIRS.md").write_text("\n".join(lines)+"\n")
    print(json.dumps(report))


if __name__=="__main__":
    main()
