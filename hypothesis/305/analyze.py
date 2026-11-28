"""Summarize #305 runs: mean macro F1 over the learning curve per arm/seed."""
import glob, json, os, re
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
res = {}
for p in sorted(glob.glob(os.path.join(here, "runs", "*", "result.json"))):
    m = re.search(r"i305-\d+-(\w+)-seed(\d)", p)
    d = json.load(open(p))
    a = d["args"]
    assert a["eval_iterations"] == 20 and a["initial_pool"] == 200 and a["query_size"] == 100
    assert a["rounds"] == 20 and d["summary"]["n_rounds"] == 20
    res.setdefault(m.group(1), {})[int(m.group(2))] = {
        "mean_f1": d["summary"]["mean_test_f1_macro"] * 100,
        "final_f1": d["summary"]["final_test_f1_macro"] * 100,
        "curve": [round(r["test_f1_macro"] * 100, 2) for r in d["records"]],
    }
seeds = [0, 1, 2]
diff = [res["it50"][s]["mean_f1"] - res["it10"][s]["mean_f1"] for s in seeds]
out = {
    "per_seed": {s: {k: {"mean_f1": res[k][s]["mean_f1"], "final_f1": res[k][s]["final_f1"]}
                     for k in res} | {"diff_it50_minus_it10_pts": diff[i]}
                 for i, s in enumerate(seeds)},
    "arm_mean": {k: float(np.mean([res[k][s]["mean_f1"] for s in seeds])) for k in res},
    "arm_std": {k: float(np.std([res[k][s]["mean_f1"] for s in seeds], ddof=1)) for k in res},
    "mean_diff_pts": float(np.mean(diff)),
    "std_diff_pts": float(np.std(diff, ddof=1)),
    "all_seeds_positive": all(x > 0 for x in diff),
    "confirmed": all(x > 0 for x in diff) and np.mean(diff) >= 0.5,
    "curves": {k: {s: res[k][s]["curve"] for s in seeds} for k in res},
}
json.dump(out, open(os.path.join(here, "summary.json"), "w"), indent=2)
print(json.dumps({k: v for k, v in out.items() if k != "curves"}, indent=2))
for k in out["curves"]:
    print(k, "seed0 curve:", out["curves"][k][0])
