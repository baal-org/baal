"""Summarize hypothesis #304 runs: mean macro F1 over the learning curve per arm and seed."""
import json
from pathlib import Path

import numpy as np

R = Path(__file__).parent / "results"
SEEDS = [0, 1, 2]
out = {"per_seed": {}, "decomposition": {}}
lines = ["| seed | it=1 mean F1 | it=10 mean F1 | diff (pts) |", "|---|---|---|---|"]
diffs = []
for s in SEEDS:
    a = json.load(open(R / f"it1_seed{s}.json"))
    b = json.load(open(R / f"it10_seed{s}.json"))
    fa, fb = a["summary"]["mean_test_f1_macro"], b["summary"]["mean_test_f1_macro"]
    d = 100 * (fb - fa)
    diffs.append(d)
    out["per_seed"][s] = {"it1": fa, "it10": fb, "diff_pts": d,
                          "final_it1": a["summary"]["final_test_f1_macro"],
                          "final_it10": b["summary"]["final_test_f1_macro"]}
    lines.append(f"| {s} | {100*fa:.2f} | {100*fb:.2f} | {d:+.2f} |")
    # Decomposition: same trained models re-evaluated with 1 or 10 averaged predictions.
    dec = {}
    for arm, run in (("acq1", a), ("acq10", b)):
        for ev in (1, 10):
            dec[f"{arm}_eval{ev}"] = 100 * float(np.mean(
                [r["extra_eval"][f"eval_it{ev}"]["test_f1_macro"] for r in run["records"]]))
    out["decomposition"][s] = dec
out["mean_diff_pts"] = float(np.mean(diffs))
out["std_diff_pts"] = float(np.std(diffs, ddof=1))
out["all_seeds_positive"] = all(d > 0 for d in diffs)
out["confirmed"] = out["all_seeds_positive"] and out["mean_diff_pts"] >= 0.5
lines.append(f"\nMean diff: {out['mean_diff_pts']:+.2f} pts (sd {out['std_diff_pts']:.2f}); "
             f"all seeds positive: {out['all_seeds_positive']}; bar met: {out['confirmed']}")
lines += ["\nDecomposition (mean macro F1 over curve, pts):",
          "| seed | acq1/eval1 | acq1/eval10 | acq10/eval1 | acq10/eval10 |", "|---|---|---|---|---|"]
for s, d in out["decomposition"].items():
    lines.append(f"| {s} | {d['acq1_eval1']:.2f} | {d['acq1_eval10']:.2f} | {d['acq10_eval1']:.2f} | {d['acq10_eval10']:.2f} |")
m = {k: np.mean([d[k] for d in out["decomposition"].values()]) for k in out["decomposition"][0]}
lines.append(f"| mean | {m['acq1_eval1']:.2f} | {m['acq1_eval10']:.2f} | {m['acq10_eval1']:.2f} | {m['acq10_eval10']:.2f} |")
out["decomposition_mean"] = m
lines.append(f"\nAcquisition effect (eval fixed at 1): {m['acq10_eval1']-m['acq1_eval1']:+.2f} pts; "
             f"(eval fixed at 10): {m['acq10_eval10']-m['acq1_eval10']:+.2f} pts")
lines.append(f"Evaluation effect (acq=10 models): {m['acq10_eval10']-m['acq10_eval1']:+.2f} pts; "
             f"(acq=1 models): {m['acq1_eval10']-m['acq1_eval1']:+.2f} pts")
json.dump(out, open(R / "summary.json", "w"), indent=2, default=float)
print("\n".join(lines))
