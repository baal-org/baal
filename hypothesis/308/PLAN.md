# Issue #308 analysis plan (written before any results)

Arms: BALD (treatment) vs Random (baseline), seeds 0,1,2, identical schedule:
VGG16 ImageNet init + MC-Dropout, 1000 random initial labels (same per seed across arms),
100 labels/round, 20 rounds (test eval at 1000..2900 labelled), 20 epochs/round, 20 MC iterations,
pool scored on a random 10k subset of the unlabelled pool each round (both arms; saves time).

Metric: test ECE (baal.utils.metrics.ECE, 10 bins) on the CIFAR-10 test split, after every round.

Primary summary: mean ECE over the learning curve (all 20 evaluation points), averaged over seeds.
Success bar ("10% better"): confirmed iff mean_BALD <= 0.90 * mean_Random, AND the relative
improvement holds in every seed pair (to exclude seed noise). Secondary (reported, not deciding):
ECE at the final budget (2900 labels).
refuted if the seed-mean improvement is clearly < 10% (incl. BALD worse). inconclusive if the
seed-mean passes but seeds disagree, or budget runs out.
