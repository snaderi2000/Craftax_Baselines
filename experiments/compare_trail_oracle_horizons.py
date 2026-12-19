"""Paired analysis of the frozen trail search-depth pilot."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

OUT = Path(__file__).resolve().parents[1]/"concept_mapping/runs/trail_30p35b_frozen_oracle_pilot"


def load(mode, width):
    data = {}
    configs = set()
    for start in range(0,256,width):
        folder = OUT / f"{mode}_{start}_{width}"
        info = json.loads((folder/"summary.json").read_text())
        configs.add((info["seed"],info["checkpoint"],info["config_sha256"]))
        with (folder/"episodes.csv").open() as stream:
            rows = [{k:int(v) for k,v in r.items()} for r in csv.DictReader(stream)]
        assert sorted(r["episode"] for r in rows) == list(range(start,start+width))
        assert sum(r["all22"] for r in rows) == info["wins"]
        for r in rows:
            assert 0<r["steps"]<=10000 and not r["mismatches"]
            assert r["checks"] == (0 if mode=="control" else r["steps"])
            data[r["episode"]] = r
    assert len(configs)==1 and len(data)==256
    return data, configs.pop()


def compare(a,b):
    gain=[i for i in a if b[i]["all22"] and not a[i]["all22"]]
    loss=[i for i in a if a[i]["all22"] and not b[i]["all22"]]
    shared=[i for i in a if a[i]["all22"] and b[i]["all22"]]
    d=len(gain)+len(loss)
    p=min(1,2*sum(math.comb(d,i) for i in range(min(len(gain),len(loss))+1))/2**d)
    return dict(gain=gain,loss=loss,both_won=len(shared),both_lost=len(a)-len(shared)-d,
                pp=100*(len(gain)-len(loss))/len(a),exact_mcnemar_p=p,
                paired_median_steps_delta=median(b[i]["steps"]-a[i]["steps"] for i in shared) if shared else None)


def main(ten_step=False):
    arms={}
    config=set()
    modes=[("control",128),("search",128),("search5",64)]
    if ten_step:
        modes.append(("search10",256))
    for name,size in modes:
        arms[name],key=load(name,size)
        config.add(key)
    assert len(config)==1
    for i in arms["control"]:
        assert len({(arm[i]["key0"],arm[i]["key1"]) for arm in arms.values()})==1
    assert len({(r["key0"],r["key1"]) for r in arms["control"].values()})==256
    report={"arms":{},"pairs":{}}
    c=arms["control"]
    for name,arm in arms.items():
        won=[r for r in arm.values() if r["all22"]]
        total_steps=sum(r["steps"] for r in arm.values())
        report["arms"][name]=dict(wins=len(won),retained=sum(c[r["episode"]]["all22"] for r in won),
            rescued=sum(not c[r["episode"]]["all22"] for r in won),
            deaths=sum(r["died"] and not r["all22"] for r in arm.values()),
            timeouts=sum(not r["died"] and not r["all22"] for r in arm.values()),
            steps=total_steps,overrides=sum(r["overrides"] for r in arm.values()),
            win_median_steps=median(r["steps"] for r in won))
    comparisons=[("control","search"),("control","search5"),("search","search5")]
    if ten_step:
        comparisons.extend((name,"search10") for name in ("control","search","search5"))
    for first,second in comparisons:
        report["pairs"][f"{second}_vs_{first}"]=compare(arms[first],arms[second])
    (OUT/("paired_ten_step.json" if ten_step else "paired_five_step.json")).write_text(json.dumps(report,indent=2)+"\n")
    if ten_step:
        lines=["# Ten-step search on the frozen 30.35B trail policy", "",
               "The same 256 episode IDs and reset keys were used for every arm. This test enumerated all 17 first actions, then sampled one nine-action continuation from the frozen policy for each candidate. Each branch had its own recurrent and trail memory and shared the actual future random draws. The score counted newly earned achievements and applied a four-point penalty for death before completion, with scoring ending on completion or termination. After executing the first move the planner searched again. The five- and ten-step comparisons used the same batch size (16), reward-only scoring, temperature (1.0) and checkpoint.","",
               "| Horizon | Wins / 256 | Retained of 246 baseline wins | Rescued of 10 baseline failures | Deaths | Unsolved timeouts | Overrides |",
               "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for name,_ in modes:
            a=report["arms"][name]
            lines.append(f"| {name} | {a['wins']} ({100*a['wins']/256:.2f}%) | {a['retained']} | {a['rescued']} | {a['deaths']} | {a['timeouts']} | {a['overrides']:,} / {a['steps']:,} ({100*a['overrides']/a['steps']:.2f}%) |")
        lines.extend(["","## Paired ten-step comparisons",""])
        for name,_ in modes[:-1]:
            pair=report["pairs"][f"search10_vs_{name}"]
            lines.append(f"- Versus {name}, ten-step search gained {len(pair['gain'])} worlds and lost {len(pair['loss'])}: {pair['pp']:+.2f} percentage points. Two-sided exact McNemar p = {pair['exact_mcnemar_p']:.4g}.")
        lines.extend(["","The predicted first-step achievements, terminal flag, and death indicator matched the factual engine for every executed move. The unit of evaluation is one sampled trajectory per world. The known-future-key design measures privileged search performance on this fixed panel.","",
                      "[Paired world IDs and scores](paired_ten_step.json) · [Evaluator](../../../experiments/evaluate_trail_oracle_pilot.py)"])
        (OUT/"TEN_STEP.md").write_text("\n".join(lines)+"\n")
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ten-step",action="store_true")
    main(parser.parse_args().ten_step)
