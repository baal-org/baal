# #305: BALD acquisition with iterations=50 vs 10 (MNIST MLP)

Script: `experiments/mlp_mcdropout.py` (from #304, plus `--eval_iterations` to decouple the
evaluation averaging from the acquisition MC samples, `--heuristic {bald,random}`, and output
paths resolved under `$HYPOTHESIS_RUN_DIR`). Settings: initial pool 200, query 100, 20 rounds,
10 epochs/round, evaluation averages 20 MC-Dropout passes in every arm. Seeds 0, 1, 2.

Mean macro F1 (×100) over the 20-round learning curve:

| seed | BALD it=10 | BALD it=50 | it50 − it10 | Random |
|---|---|---|---|---|
| 0 | 35.95 | 36.27 | +0.31 | 68.17 |
| 1 | 34.01 | 31.05 | −2.96 | 64.49 |
| 2 | 41.33 | 34.03 | −7.30 | 61.15 |
| mean | 37.10 | 33.78 | **−3.32** (sd 3.82) | 64.60 |

Verdict: **refuted** (bar: it50 > it10 on every seed and mean diff ≥ +0.5).
Both BALD arms sit about 30 points below random acquisition.

Raw records: `runs/*/result.json`; summary + curves: `summary.json` (`analyze.py`).
