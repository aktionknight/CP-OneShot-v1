"""Fit a fused-score threshold and evaluate held-out labelled scenes."""

import json
from pathlib import Path

import numpy as np

from ml_pipeline.robot_pipeline import MODEL_RECIPE


def confusion(examples, threshold):
    counts = dict(tp=0, tn=0, fp=0, fn=0)
    for score, good in examples:
        if score >= threshold:
            counts["tp" if good else "fp"] += 1
        else:
            counts["fn" if good else "tn"] += 1
    return counts


def fit_threshold(rows):
    groups = {"fit": [], "holdout": []}
    seen = set()
    for row in rows:
        split, scene, score, good = (row[k] for k in ("split", "scene", "score", "good"))
        if (split not in groups or not isinstance(scene, str) or not scene
                or type(good) is not bool or not 0 <= score <= 1):
            raise ValueError("Expected split, scene, score in [0, 1], and boolean good label")
        if scene in seen:
            raise ValueError("Use one labelled top grasp per independent observation")
        seen.add(scene)
        groups[split].append((score, good))
    if any({good for _, good in examples} != {True, False} for examples in groups.values()):
        raise ValueError("Fit and holdout need both good and bad examples")

    def cost(threshold):
        c = confusion(groups["fit"], threshold)
        false_accepts = c["fp"] / (c["fp"] + c["tn"])
        false_rejects = c["fn"] / (c["fn"] + c["tp"])
        return (false_accepts + false_rejects, false_accepts, -threshold)

    scores = sorted({0., 1., *(float(score) for score, _ in groups["fit"])})
    thresholds = scores + [(low + high) / 2 for low, high in zip(scores, scores[1:])]
    threshold = min(thresholds, key=cost)
    return threshold, {split: confusion(examples, threshold) for split, examples in groups.items()}


def calibrate(labels: Path, output: Path, plot: Path, alpha: float):
    from matplotlib.figure import Figure

    rows = json.loads(labels.read_text(encoding="utf-8-sig"))
    threshold, metrics = fit_threshold(rows)
    figure = Figure(figsize=(9, 3.6), layout="constrained")
    for axis, split in zip(figure.subplots(1, 2), ("fit", "holdout")):
        for good, label, colour in [(True, "Good", "tab:green"), (False, "Bad", "tab:red")]:
            scores = [r["score"] for r in rows if r["split"] == split and r["good"] == good]
            axis.hist(scores, bins=np.linspace(0, 1, 21), alpha=0.6, color=colour, label=label)
        axis.axvline(threshold, color="black", linestyle="--", label="Threshold")
        axis.set(title=split.capitalize(), xlabel="Top fused score", ylabel="Labelled observations")
        axis.legend()
    figure.savefig(plot)
    payload = {"alpha": alpha, "beta": 1 - alpha, "threshold": threshold,
               "model_recipe": MODEL_RECIPE, "metrics": metrics, "label_file": labels.name}
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
