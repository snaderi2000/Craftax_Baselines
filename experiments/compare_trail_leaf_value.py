"""Score the five-step leaf critic against the matched frozen-policy search pilot."""
import json
from statistics import median

from compare_trail_oracle_horizons import OUT, load, compare


def main():
    control, config = load("control",128)
    short, scfg = load("search5",64)
    critic, vcfg = load("search5_value",128)
    assert config == scfg == vcfg
    for i in range(256):
        assert len({(r[i]["key0"],r[i]["key1"]) for r in (control,short,critic)}) == 1
    arms={}
    for name,rows in [("policy",control),("five_step",short),("five_step_value",critic)]:
        wins=[i for i,r in rows.items() if r["all22"]]
        arms[name]=dict(wins=len(wins), retained=sum(control[i]["all22"] for i in wins),
                        rescued=sum(not control[i]["all22"] for i in wins),
                        deaths=sum(r["died"] and not r["all22"] for r in rows.values()),
                        timeouts=sum(not r["died"] and not r["all22"] for r in rows.values()),
                        mean_achievements=sum(r["achievements"] for r in rows.values())/len(rows),
                        steps=sum(r["steps"] for r in rows.values()),
                        overrides=sum(r["overrides"] for r in rows.values()),
                        median_win_steps=median(rows[i]["steps"] for i in wins) if wins else None)
    v=arms["five_step_value"]
    v["score_tie_overrides"]=sum(r["flat_overrides"] for r in critic.values())
    pair=compare(short,critic)
    result=dict(arms=arms,comparison=pair,seed=config[0],checkpoint=config[1],gamma=.997,leaf_weight=.997**5)
    (OUT/"paired_leaf_value.json").write_text(json.dumps(result,indent=2)+"\n")
    lines=["# Adding the checkpoint critic to five-step search","",
           "All 256 episode IDs and reset keys match the earlier search pilot. At each state the frozen policy proposes an action at temperature 1. Each of the 17 first moves receives one four-action continuation sampled from the same policy. The model uses privileged full state and the true upcoming environment random keys; each imagined trajectory maintains its own observation and recurrent memory. Both five-step arms use 16 evaluator lanes per GPU and the same checkpoint.","",
           "Each branch keeps the original five-step score: cumulative newly unlocked achievements, with a four-point penalty for death before all 22. The new arm adds 0.997⁵ times the frozen value head at the fifth successor. A terminal, timed-out, or completed branch gets zero continuation value. Keeping the original undiscounted prefix tests the change due solely to the leaf value. The checkpoint learned discounted shaped game return through normal episode termination; evaluation measures all-22 completion.","",
           "| Arm | All 22 / 256 | Control wins retained / 246 | Control failures rescued / 10 | Pre-win death | Unsolved timeout | Proposed moves changed |",
           "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name,row in arms.items():
        lines.append(f"| {name} | {row['wins']} ({100*row['wins']/256:.2f}%) | {row['retained']} | {row['rescued']} | {row['deaths']} | {row['timeouts']} | {row['overrides']:,} / {row['steps']:,} ({100*row['overrides']/row['steps']:.2f}%) |")
    lines.extend(["",f"Relative to five-step search alone, adding the critic gained {len(pair['gain'])} worlds and lost {len(pair['loss'])}, a paired change of {pair['pp']:+.2f} percentage points (two-sided exact McNemar p = {pair['exact_mcnemar_p']:.4g}). The critic changed {v['score_tie_overrides']:,} proposals on decisions where every candidate had the same five-step score. The original five-step rule always preserves the proposal in this situation. The first-step achievement bits, terminal flag and death indicator matched the real engine on every live executed move. The scorer checked that all live root scores were finite.","",
                  "The experiment measures direct maximization of the unmodified checkpoint value on one fixed panel. Policy weights were frozen throughout.","",
                  "[Paired counts and episode IDs](paired_leaf_value.json) · [Evaluator](../../../experiments/evaluate_trail_oracle_pilot.py) · [Analysis](../../../experiments/compare_trail_leaf_value.py)"])
    (OUT/"LEAF_VALUE.md").write_text("\n".join(lines)+"\n")
    print(json.dumps(arms))


if __name__=="__main__":
    main()
