"""Validate and summarize the paired five-step override experiment."""
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "concept_mapping/runs/trail_30p35b_frozen_oracle_pilot"
HOLDOUT = OUT / "override_holdout"
SAFETY = "search5_safety"
GAIN = "search5_achievement"
LABEL = {"control": "Policy alone", "search5": "Combined search", SAFETY: "Death veto", GAIN: "Achievement gain"}


def load(base, mode, seed, width, identity):
    rows = {}
    for start in range(0, 256, width):
        folder = base / f"{mode}_{start}_{width}"
        info = json.loads((folder / "summary.json").read_text())
        assert (info["mode"], info["seed"], info["start"], info["count"]) == (mode, seed, start, width)
        identity.add((info["checkpoint"], info["config_sha256"]))
        with (folder / "episodes.csv").open() as file:
            batch = [{k: int(v) for k, v in r.items()} for r in csv.DictReader(file)]
        assert len(batch) == width and {r["episode"] for r in batch} == set(range(start, start + width))
        assert sum(r["all22"] for r in batch) == info["wins"]
        for r in batch:
            assert r["all22"] == int(r["achievements"] == 22) and 0 < r["steps"] <= 10000
            assert r["mismatches"] == 0 and r["checks"] == (0 if mode == "control" else r["steps"])
            if mode in (SAFETY, GAIN):
                criterion = "safety_changes" if mode == SAFETY else "gain_changes"
                assert r["overrides"] == r[criterion]
            rows[r["episode"]] = r
    return rows


def keys(rows):
    return {(i, r["key0"], r["key1"]) for i, r in rows.items()}


def compare(reference, candidate):
    rescued = sorted(i for i in reference if not reference[i]["all22"] and candidate[i]["all22"])
    lost = sorted(i for i in reference if reference[i]["all22"] and not candidate[i]["all22"])
    n = len(rescued) + len(lost)
    p = min(1, 2 * sum(math.comb(n, k) for k in range(min(len(rescued), len(lost)) + 1)) / 2**n)
    return dict(rescued=rescued, lost=lost, delta_pp=100*(len(rescued)-len(lost))/len(reference), exact_p=p)


def summarize(panel):
    reference = panel["control"]
    result = {}
    for mode, rows in panel.items():
        assert keys(rows) == keys(reference)
        unchanged = [i for i, r in rows.items() if r["overrides"] == 0]
        untouched_differences = [i for i in unchanged if any(rows[i][key] != reference[i][key] for key in ("steps", "all22", "achievements", "died"))]
        record = dict(untouched_differences=untouched_differences, worlds_with_overrides=len(rows)-len(unchanged), wins=sum(r["all22"] for r in rows.values()),
                      deaths=sum(r["died"] for r in rows.values() if not r["all22"]),
                      overrides=sum(r["overrides"] for r in rows.values()),
                      live_steps=sum(r["steps"] for r in rows.values()),
                      vs_policy=compare(reference, rows), vs_combined=compare(panel["search5"], rows))
        record["timeouts"] = 256 - record["wins"] - record["deaths"]
        if mode in (SAFETY, GAIN):
            record["both_override_reasons"] = sum(r["both_changes"] for r in rows.values())
        result[mode] = record
    return result


def audit_veto(directory, seed):
    folder = directory / f"{SAFETY}_0_256"
    if not (folder / "summary.json").exists():
        return None
    main_rows = load(folder.parent, SAFETY, seed, 256, set())
    def read(name):
        with (folder / name).open() as f:
            return {int(x["episode"]): {k:int(v) for k,v in x.items()} for x in csv.DictReader(f)}
    repeated, disabled = read("repeat_veto.csv"), read("no_veto.csv")
    touched = {i for i,r in main_rows.items() if r["overrides"]}
    untouched = sorted(set(main_rows) - touched)[:32]
    assert set(repeated) == set(disabled) == touched.union(untouched)
    fields = ("key0","key1","all22","achievements","steps","died","overrides")
    repeat_diff = [i for i in repeated if any(main_rows[i][k]!=repeated[i][k] for k in fields)]
    untouched_diff = [i for i in untouched if any(repeated[i][k]!=disabled[i][k] for k in fields)]
    assert all(r["overrides"] == 0 for r in disabled.values())
    pair = compare(disabled,repeated)
    valid = not (repeat_diff or untouched_diff)
    wins = sum(r["all22"] for r in main_rows.values())
    vetoes = sum(r["overrides"] for r in main_rows.values())
    control = load(HOLDOUT if seed==29005189 else OUT,"control",seed,256,set())
    paired_control = {**main_rows, **disabled}
    outcomes = ("key0","key1","all22","achievements","steps","died")
    standalone_diff = [i for i,r in paired_control.items() if any(r[k]!=control[i][k] for k in outcomes)]
    return dict(reproduced=valid, standalone_control_differences=standalone_diff, trajectories_repeated=len(repeated), untouched_checked=len(untouched),
                repeat_differences=repeat_diff, untouched_differences=untouched_diff,
                vetoed_worlds=sorted(touched), vetoes=vetoes, wins_enabled=wins,
                wins_disabled=(wins - len(pair["rescued"]) + len(pair["lost"]) if valid else None),
                rescued=pair["rescued"], lost=pair["lost"], exact_p=(pair["exact_p"] if valid else None))


def main():
    identity = set()
    selected = json.loads((HOLDOUT / "selection.json").read_text())["chosen"]
    primary = {m: load(OUT, m, 12015183, w, identity) for m, w in [("control",256), ("search5",256), (SAFETY,256), (GAIN,256)]}
    fresh = {m: load(HOLDOUT, m, 29005189, 256, identity) for m in ["control","search5",selected]}
    assert len(identity) == 1
    k1,k2 = [{(a,b) for _,a,b in keys(p["control"])} for p in [primary,fresh]]
    assert len(k1)==len(k2)==256 and k1.isdisjoint(k2)
    archived = {m: load(OUT, m, 12015183, w, identity) for m,w in [("control",128),("search5",64)]}
    assert len(identity)==1 and keys(archived["control"])==keys(primary["control"])
    archive_changes = {m: compare(archived[m],primary[m]) for m in archived}
    archive_turnover = compare(archived["control"], archived["search5"])
    archive_overlap = {group:{m:sum(primary[m][i]["all22"] for i in archive_turnover[group]) for m in [SAFETY,GAIN]} for group in ["rescued","lost"]}
    panels = {"Original panel": summarize(primary), "Fresh confirmation": summarize(fresh)}
    original = panels["Original panel"]
    assert selected == max([SAFETY, GAIN], key=lambda m:(original[m]["wins"], -original[m]["overrides"], m==SAFETY))
    overlap = {}
    for group in ["rescued", "lost"]:
        ids = original["search5"]["vs_policy"][group]
        overlap[group] = {str(i): [LABEL[m] for m in [SAFETY, GAIN] if primary[m][i]["all22"]] for i in ids}
    isolated_pair = compare(primary[SAFETY], primary[GAIN])
    data = dict(isolated_pair_gain_vs_safety=isolated_pair, selected=selected, archived_reference_changes=archive_changes, archive_overlap=archive_overlap, panels=panels, combined_discordant_worlds_won_by_isolated_rules=overlap)
    audits = {label: r for label, r in [
        ("original panel",audit_veto(OUT / "override_diagnostic_audit",12015183)),
        ("fresh panel",audit_veto(HOLDOUT / "veto_counterfactual",29005189)),
    ] if r is not None}
    data["runtime_veto_audit"] = audits
    (HOLDOUT / "paired_results.json").write_text(json.dumps(data,indent=2)+"\n")
    doc = ["# Five-step search with isolated override rules", "",
           f"On the original panel, {LABEL[selected].lower()} won the prespecified selection. Both panels contain 256 keyed worlds. The selected rule was fixed before its fresh evaluation.", ""]
    for title, results in panels.items():
        doc.extend([f"## {title}", "", "| Rule | All 22 | Deaths / timeouts among failures | Wins gained / lost vs policy | Exact paired p | Overrides / live decisions |",
                    "|---|---:|---:|---:|---:|---:|"])
        for mode,r in results.items():
            pair=r["vs_policy"]
            doc.append(f'| {LABEL[mode]} | {r["wins"]}/256 ({100*r["wins"]/256:.2f}%) | {r["deaths"]} / {r["timeouts"]} | {len(pair["rescued"])} / {len(pair["lost"])} | {pair["exact_p"]:.4g} | {r["overrides"]:,} / {r["live_steps"]:,} |')
        doc.append("")
    doc.extend(["The two isolated rules failed on different worlds. Switching from death veto to achievement gain rescued %d worlds and lost %d (paired exact p = %.4g)." % (len(isolated_pair["rescued"]),len(isolated_pair["lost"]),isolated_pair["exact_p"]), "", "## Comparison with combined search", ""])
    for title, results in panels.items():
        for m in [SAFETY, GAIN]:
            if m in results:
                pair=results[m]["vs_combined"]
                doc.append(f'- {title}, {LABEL[m].lower()} gained {len(pair["rescued"])} and lost {len(pair["lost"])} wins relative to combined search (paired exact p = {pair["exact_p"]:.4g}).')
    doc.extend(["", "## Worlds where combined search changed the original outcome", ""])
    for group,worlds in overlap.items():
        counts={LABEL[m]:sum(LABEL[m] in wins for wins in worlds.values()) for m in [SAFETY, GAIN]}
        doc.append(f'- Among the {len(worlds)} {"world" if len(worlds)==1 else "worlds"} {group} by combined search relative to the frozen policy, death veto won {counts[LABEL[SAFETY]]} and achievement gain won {counts[LABEL[GAIN]]}.')
    doc.extend(["", "The archived reference used smaller reset shards and a different control batch size. Under the matched rerun, the control gained %d and lost %d archived wins. Combined search gained %d and lost %d." % tuple(len(archive_changes[m][k]) for m in ("control","search5") for k in ("rescued","lost")), ""])
    for group,counts in archive_overlap.items():
        n=len(archive_turnover[group])
        doc.append(f'Of the {n} worlds {group} by the archived combined planner relative to the archived policy, the death veto won {counts[SAFETY]} and achievement gain won {counts[GAIN]}.')
    for title,results in panels.items():
        r=results[SAFETY]
        doc.append(f'{title}. On {256-r["worlds_with_overrides"]} worlds the veto never intervened. Of these, {len(r["untouched_differences"])} differed in length, outcome or achievement count from the separately compiled control. The separately compiled comparisons describe observed solve rates and cannot by themselves attribute those differences to vetoes. Combined search intervened on {results["search5"]["worlds_with_overrides"]} worlds.')
    doc.extend(["", "The search enumerated 17 first actions and simulated four more sampled policy actions per branch. It had access to the actual random keys. All comparisons used the same frozen checkpoint and matched reset keys within each panel. Both search modes had zero mismatches in the chosen first step’s achievements and terminal/death indicators. Exact paired p-values use the two-sided binomial test on discordant worlds.", "", "[Selection protocol](override_holdout/PROTOCOL.md) · [Paired counts and world IDs](override_holdout/paired_results.json)", ""])
    for label,audit in audits.items():
        doc.extend([f"## Same-executable veto audit on the {label}", "",
                    f'The veto intervened {audit["vetoes"]} times across {len(audit["vetoed_worlds"])} worlds in the runtime-switch executable. We replayed all intervened worlds and {audit["untouched_checked"]} untouched controls in both switch positions, using the same compiled code. Replaying with the enabled switch produced {len(audit["repeat_differences"])} differences from the first pass. The untouched controls had {len(audit["untouched_differences"])} on/off differences.', ""])
        if audit["reproduced"]:
            doc.append(f'The policy won {audit["wins_disabled"]}/256 with the veto disabled and {audit["wins_enabled"]}/256 with it enabled. The veto rescued {len(audit["rescued"])} and lost {len(audit["lost"])} worlds (two-sided exact paired p = {audit["exact_p"]:.4g}). For worlds with zero vetoes the enabled path is itself the disabled path. This comparison isolates the effect of the veto within this executable. The reconstructed disabled control differed from the standalone, matched-batch control on {len(audit["standalone_control_differences"])} of 256 trajectories.')
        else:
            doc.append("Trace reproducibility checks failed. A causal win difference for the veto could not be established from this replay.")
        doc.append("")
    (OUT/"OVERRIDE_ABLATION.md").write_text("\n".join(doc))
    print("\n".join(doc))


if __name__=="__main__":
    main()
