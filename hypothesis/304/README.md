# Hypothesis #304: more MC iterations (10 vs 1) improve macro F1 over the AL curve

**Verdict: refuted.** `iterations=10` is *worse* than `iterations=1` on every seed, by 26.8 macro-F1 points on average.

## Setup
- Script: `experiments/mlp_mcdropout.py` (MNIST MLP with MC-Dropout and BALD), now run through `ActiveLearningExperiment`, with `--seed`, macro F1 (`torchmetrics` `MulticlassF1Score(average="macro")`) and JSON output added.
- Both arms use the same settings: 200 random initial labels, 100 labels per round, 20 rounds (200 to 2,100 labels), 10 epochs per round, SGD with lr 1e-3, seeds 0, 1 and 2. The only change between arms is `--iterations`.
- Evaluation set: the MNIST test split (10k). Metric: macro F1 after every round, averaged over the 20 rounds.
- Driver: `run_all.sh`. Analysis: `analyze.py` writes `results/summary.json`. Raw per-round records and logs are in `results/`.
- Round 0 (same initial pool and training, evaluated with 1 pass) gives the same F1 in both arms for every seed, which confirms the initial pools match.

## Result (mean macro F1 over the curve, points)
| seed | it=1 | it=10 | diff |
|---|---|---|---|
| 0 | 64.60 | 35.91 | -28.69 |
| 1 | 61.87 | 33.91 | -27.96 |
| 2 | 64.97 | 41.26 | -23.71 |
| mean | 63.81 | 37.03 | **-26.79** (sd 2.69) |

Final F1 at 2,100 labels: it=1 is 78.8, 79.3 and 78.6; it=10 is 51.5, 57.7 and 58.3.

## Where the effect comes from
Each round, the trained model was also evaluated with 1 and 10 averaged passes. The RNG state was restored afterwards, so the main runs are unaffected.

| mean over seeds | eval 1 pass | eval 10 passes |
|---|---|---|
| acquisition with 1 iteration | 63.81 | 66.46 |
| acquisition with 10 iterations | 36.18 | 37.10 |

- **Acquisition effect: about -28 points.** This accounts for the entire gap.
- **Evaluation-averaging effect: +0.9 to +2.7 points.** Averaging more passes at evaluation helps slightly, as expected.

Why acquisition drives the gap: with `iterations=1`, BALD's mutual information is exactly 0 for every pool item. `reorder_indices` then returns the pool in reverse index order, so the `iterations=1` arm is in effect random sampling (MNIST's order is not sorted by class). With 10 iterations, BALD really does query the most uncertain points. With this weak, cold-started model (lr 1e-3, few labels), that produces a much worse labelled set than random sampling. This is the familiar cold-start failure of uncertainty sampling.

## Caveats
- One model and dataset with the script's default hyperparameters (the models are under-trained). The comparison is really "BALD vs (effectively) random acquisition", not "more vs fewer MC samples for the same acquisition rule".
- Compute used: about 5 minutes of wall-clock for the 6 runs, plus about 1 minute for setup and the smoke test.
