"""Issue #308: does active learning (BALD) give better test ECE than random sampling on CIFAR-10?

Same setup as experiments/vgg_mcdropout_cifar10.py (VGG16 ImageNet init, MC-Dropout, 1000 random
initial labels, 100 labels/round, 20 MC iterations, 20 epochs/round), with:
  --heuristic {bald,random}, --seed, --data_dir, --output, and an explicit labelling budget.
Test metrics: loss, accuracy, ECE (baal.utils.metrics.ECE, 10 bins), computed by the protected
ActiveLearningExperiment evaluation loop. Results are written to JSON after every round.
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
from torch import optim
from torch.hub import load_state_dict_from_url
from torch.nn import CrossEntropyLoss
from torchvision import datasets
from torchvision.models import vgg16
from torchvision.transforms import transforms

from baal import ModelWrapper
from baal.active import ActiveLearningDataset
from baal.active.heuristics import BALD, Random
from baal.active.stopping_criteria import LabellingBudgetStoppingCriterion
from baal.bayesian.dropout import patch_module
from baal.experiments.base import ActiveLearningExperiment
from baal.modelwrapper import TrainingArgs
from baal.utils.metrics import ECE, Accuracy


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--heuristic", choices=["bald", "random"], required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch_size", default=32, type=int)
    p.add_argument("--initial_pool", default=1000, type=int)
    p.add_argument("--query_size", default=100, type=int)
    p.add_argument("--al_steps", default=20, type=int, help="number of labelling rounds")
    p.add_argument("--pool_size", default=10000, type=int, help="random pool subset scored per round")
    p.add_argument("--lr", default=0.001, type=float)
    p.add_argument("--iterations", default=20, type=int, help="MC iterations")
    p.add_argument("--learning_epoch", default=20, type=int)
    p.add_argument("--workers", default=8, type=int)
    p.add_argument("--data_dir", default=os.environ.get("HYPOTHESIS_DATA_DIR", "/tmp") + "/cifar10")
    p.add_argument("--output", required=True)
    return p.parse_args()


def get_datasets(root, initial_pool):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(30),
        transforms.ToTensor(),
        transforms.Normalize(3 * [0.5], 3 * [0.5]),
    ])
    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(3 * [0.5], 3 * [0.5]),
    ])
    train_ds = datasets.CIFAR10(root, train=True, transform=transform, download=True)
    test_set = datasets.CIFAR10(root, train=False, transform=test_transform, download=True)
    active_set = ActiveLearningDataset(train_ds, pool_specifics={"transform": test_transform})
    active_set.label_randomly(initial_pool)
    return active_set, test_set


class LoggingHeuristic:
    """Delegates to a real heuristic; snapshots test metrics + labelled size before each labelling."""

    def __init__(self, inner, wrapper, active_set, out_path, meta):
        self.inner, self.wrapper, self.active_set = inner, wrapper, active_set
        self.out_path, self.meta, self.rounds = out_path, meta, []
        self.t0 = time.time()

    def get_ranks(self, predictions):
        m = self.wrapper.get_metrics("test")
        rec = {"labelled": len(self.active_set), "elapsed_s": time.time() - self.t0}
        rec.update({k: float(v) for k, v in m.items()})
        self.rounds.append(rec)
        print("ROUND", json.dumps(rec), flush=True)
        with open(self.out_path, "w") as f:
            json.dump({**self.meta, "rounds": self.rounds}, f, indent=1)
        return self.inner.get_ranks(predictions)


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    use_cuda = torch.cuda.is_available()
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    active_set, test_set = get_datasets(args.data_dir, args.initial_pool)

    model = vgg16(weights=None, num_classes=10)
    weights = load_state_dict_from_url("https://download.pytorch.org/models/vgg16-397923af.pth")
    weights = {k: v for k, v in weights.items() if "classifier.6" not in k}
    model.load_state_dict(weights, strict=False)
    model = patch_module(model)
    if use_cuda:
        model.cuda()
    optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)
    wrapper = ModelWrapper(model, TrainingArgs(
        optimizer=optimizer, criterion=CrossEntropyLoss(), epoch=args.learning_epoch,
        use_cuda=use_cuda, batch_size=args.batch_size, workers=args.workers))
    wrapper.add_metric("accuracy", lambda: Accuracy())
    wrapper.add_metric("ece", lambda: ECE(n_bins=10))

    inner = BALD() if args.heuristic == "bald" else Random(seed=args.seed)
    heuristic = LoggingHeuristic(inner, wrapper, active_set, args.output, {"args": vars(args)})

    experiment = ActiveLearningExperiment(
        trainer=wrapper, al_dataset=active_set, eval_dataset=test_set, heuristic=heuristic,
        query_size=args.query_size, iterations=args.iterations, pool_size=args.pool_size,
        criterion=LabellingBudgetStoppingCriterion(active_set, labelling_budget=args.query_size * args.al_steps),
    )
    records = experiment.start()
    with open(args.output, "w") as f:
        json.dump({"args": vars(args), "rounds": heuristic.rounds,
                   "records": [{k: float(v) for k, v in r.items()} for r in records],
                   "complete": True}, f, indent=1)
    print("DONE", len(records), "rounds")


if __name__ == "__main__":
    main()
