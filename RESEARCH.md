---
# Read by the bb Hypothesis plugin. The frontmatter is enforced; the prose below goes to the agent verbatim.
# {config} is the experiment script plus its flags, e.g. `experiments/vgg_mcdropout_cifar10.py --seed 1 --query_size 50`.
# The plugin builds the Python environment in {env} from these steps (once, shared, by default).
setup:
  - uv venv {env} --python 3.11 --allow-existing
  - uv pip install --python {env}/bin/python -e . torchvision
train_cmd: "{env}/bin/python {config}"
# Runs import baal from the experiment's worktree, not from the shared environment's checkout.
env:
  PYTHONPATH: "{worktree}"
# No eval_cmd: ActiveLearningExperiment evaluates on the test set after every labelling round.
# Globs the agent may change.
editable:
  - experiments/**
  - baal/active/heuristics/**
  - baal/bayesian/**
# Globs the agent must not change. A diff touching any of them fails the issue with `eval-violation`.
protected:
  - baal/utils/metrics.py
  - baal/metrics/**
  - baal/experiments/**
  - baal/active/dataset/**
  - tests/**
wandb_project: baal
wandb_entity: baal-org
# Total run time per issue, in hours. An issue can lower or raise it.
default_budget_hours: 48
seeds: 3
# Datasets shared by every experiment ({data}, $HYPOTHESIS_DATA_DIR). Relative to this checkout; git-ignored.
data_dir: data/shared
---

# How to run experiments in baal

baal is a Bayesian active learning library. A hypothesis here is almost always about an
acquisition heuristic, an uncertainty estimate (MC-Dropout and friends), or the active
learning schedule, and the evidence is a **learning curve**: test performance as a function
of the number of labelled examples.

## Baseline

- `experiments/vgg_mcdropout_cifar10.py`: VGG16 (ImageNet weights) with MC-Dropout, BALD,
  1,000 random initial labels, 100 labels per round, 20 MC iterations, 20 epochs per round.
  This is the default baseline unless an issue names another.
- `experiments/mlp_mcdropout.py`: MNIST MLP. Use it for quick smoke runs (minutes, not hours).

`ActiveLearningExperiment.start()` returns one record per labelling round with the labelled-set
size and the test metrics. Those records are the raw evidence: keep them for every run.

## Metrics

- Report the learning curve: test accuracy and test loss for each labelled-set size.
- Summarize it with **mean test accuracy over the curve** (area under the learning curve, normalized)
  and **test accuracy at the final budget**. The issue's success bar says which one decides.
- The CIFAR-10 test split is the evaluation set. Do not tune anything on it.

## Seeds

The example scripts hard-code `random.seed(1337)` and `torch.manual_seed(1337)`. Before the first
real run, add a `--seed` flag to the script you use (scripts are editable) and run every arm with
seeds 0, 1 and 2, or with as many seeds as the issue asks for. Report each seed, not only the mean.

## Comparing arms

Always run the baseline and the treatment with the same seeds, labelled-set schedule and
epochs. If the issue gives no baseline run, run the baseline yourself within the budget.

## Practical notes

- The Python environment is built by the plugin from `setup` and shared between experiments. Do not create virtualenvs or install packages; if an experiment truly needs a new dependency, say so in the report.

- One GPU (RTX 5070 Ti). A full VGG16/CIFAR-10 curve takes hours. Smoke-test with
  `--iterations 2 --learning_epoch 1` before launching full runs, and count that time against the budget.
- Datasets live in the shared directory `{data}` (`$HYPOTHESIS_DATA_DIR` in scripts), e.g.
  `--data_dir {data}/mnist`. The example scripts download into the current directory or `/tmp`
  by default, so always pass the shared directory instead of downloading into the worktree.
- The experiment scripts do not log to Weights & Biases yet. Until they do, save each run's records
  as JSON next to the run and link them in the report.
- Library changes go in `baal/active/heuristics/` or `baal/bayesian/`. `baal/experiments/` (the
  experiment loop and its evaluation) and the metrics code are protected: changing them fails the issue.
