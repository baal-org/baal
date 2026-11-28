"""MNIST MLP with MC-Dropout and BALD, run through `ActiveLearningExperiment`.

Example:
    python experiments/mlp_mcdropout.py --seed 0 --iterations 10 --output results.json
"""

import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.cuda
from torch import nn, optim
from torchmetrics.classification import MulticlassF1Score
from torchvision import transforms
from torchvision.datasets import MNIST

from baal import ActiveLearningDataset, ModelWrapper
from baal.active.heuristics import BALD, Random
from baal.active.stopping_criteria import LabellingBudgetStoppingCriterion
from baal.bayesian.dropout import patch_module
from baal.experiments.base import ActiveLearningExperiment
from baal.modelwrapper import TrainingArgs


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--iterations", type=int, default=20, help="MC-Dropout samples used for acquisition."
    )
    parser.add_argument(
        "--eval_iterations",
        type=int,
        default=None,
        help="MC-Dropout predictions averaged at evaluation (defaults to --iterations).",
    )
    parser.add_argument("--heuristic", choices=["bald", "random"], default="bald")
    parser.add_argument("--initial_pool", type=int, default=200)
    parser.add_argument("--query_size", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=20, help="Number of labelling rounds.")
    parser.add_argument("--learning_epoch", type=int, default=10)
    parser.add_argument("--data_dir", type=str, default="/tmp")
    parser.add_argument(
        "--extra_eval_iterations",
        type=int,
        nargs="*",
        default=[],
        help="Also evaluate each round with these numbers of averaged predictions "
        "(diagnostic only; RNG state is restored so the main run is unaffected).",
    )
    parser.add_argument("--output", type=str, default=None, help="Where to write JSON records.")
    return parser.parse_args()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _to_python(d):
    out = {}
    for k, v in d.items():
        if isinstance(v, (np.ndarray, np.generic)):
            v = v.tolist()
        elif isinstance(v, torch.Tensor):
            v = v.detach().cpu().tolist()
        out[k] = v
    return out


def main():
    args = parse_args()
    seed_everything(args.seed)
    use_cuda = torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"

    train_transform = transforms.Compose([transforms.RandomRotation(30), transforms.ToTensor()])
    test_transform = transforms.ToTensor()
    train_ds = MNIST(args.data_dir, train=True, transform=train_transform, download=True)
    test_ds = MNIST(args.data_dir, train=False, transform=test_transform, download=True)

    # Uses an ActiveLearningDataset to help us split labelled and unlabelled examples.
    al_dataset = ActiveLearningDataset(train_ds, pool_specifics={"transform": test_transform})
    al_dataset.label_randomly(args.initial_pool)

    # Creates an MLP to classify MNIST
    model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(784, 512),
        nn.Dropout(),
        nn.Linear(512, 512),
        nn.Dropout(),
        nn.Linear(512, 10),
    )
    model = patch_module(model)  # Set dropout layers for MC-Dropout.
    model = model.to(device)

    optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9, weight_decay=5e-4)
    wrapper = ModelWrapper(
        model=model,
        args=TrainingArgs(
            criterion=nn.CrossEntropyLoss(),
            optimizer=optimizer,
            batch_size=32,
            epoch=args.learning_epoch,
            use_cuda=use_cuda,
        ),
    )
    wrapper.add_metric("accuracy", lambda: MulticlassF1Score(10, average="micro").to(device))
    wrapper.add_metric("f1_macro", lambda: MulticlassF1Score(10, average="macro").to(device))

    experiment = ActiveLearningExperiment(
        trainer=wrapper,
        al_dataset=al_dataset,
        eval_dataset=test_ds,
        heuristic=BALD() if args.heuristic == "bald" else Random(seed=args.seed),
        query_size=args.query_size,
        iterations=args.iterations,
        criterion=LabellingBudgetStoppingCriterion(
            al_dataset, labelling_budget=args.query_size * args.rounds
        ),
    )

    eval_iterations = args.iterations if args.eval_iterations is None else args.eval_iterations
    base_evaluate = experiment.adapter.evaluate

    def fixed_evaluate(dataset, average_predictions):
        # Evaluation averaging is decoupled from the acquisition `iterations`.
        return base_evaluate(dataset, average_predictions=eval_iterations)

    experiment.adapter.evaluate = fixed_evaluate

    if args.extra_eval_iterations:
        # Diagnostic: evaluate the same trained model with other numbers of averaged
        # predictions, without perturbing the RNG stream of the main experiment.
        adapter = experiment.adapter
        original_evaluate = base_evaluate
        extra_log = []

        def evaluate(dataset, average_predictions):
            cpu_state = torch.get_rng_state()
            cuda_state = torch.cuda.get_rng_state_all() if use_cuda else None
            extra = {}
            for it in args.extra_eval_iterations:
                m = original_evaluate(dataset, average_predictions=it)
                extra[f"eval_it{it}"] = {
                    "test_f1_macro": float(m["test_f1_macro"]),
                    "test_accuracy": float(m["test_accuracy"]),
                }
            torch.set_rng_state(cpu_state)
            if use_cuda:
                torch.cuda.set_rng_state_all(cuda_state)
            extra_log.append(extra)
            return original_evaluate(dataset, average_predictions=eval_iterations)

        adapter.evaluate = evaluate

    start = time.time()
    records = experiment.start()
    elapsed = time.time() - start
    records = [_to_python(r) for r in records]
    for i, r in enumerate(records):
        r["labelled"] = args.initial_pool + i * args.query_size
    if args.extra_eval_iterations:
        for r, extra in zip(records, extra_log):
            r["extra_eval"] = extra

    f1 = [r["test_f1_macro"] for r in records]
    summary = {
        "mean_test_f1_macro": float(np.mean(f1)),
        "final_test_f1_macro": float(f1[-1]),
        "mean_test_accuracy": float(np.mean([r["test_accuracy"] for r in records])),
        "n_rounds": len(records),
        "eval_iterations": eval_iterations,
        "elapsed_sec": elapsed,
    }
    print(json.dumps(summary, indent=2))
    if args.output:
        run_dir = os.environ.get("HYPOTHESIS_RUN_DIR")
        if run_dir and not os.path.isabs(args.output):
            args.output = os.path.join(run_dir, args.output)
        with open(args.output, "w") as f:
            json.dump({"args": vars(args), "summary": summary, "records": records}, f, indent=2)


if __name__ == "__main__":
    main()
