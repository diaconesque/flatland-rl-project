import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")       # salvam in fisier, fara fereastra
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))
from experiments.configs import ABLATION_VARIANTS

FIG_DIR = ROOT / "report" / "figuri"
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
MA_WINDOW = 20      # ca in laborator


def is_stub(run_dir):
    with open(Path(run_dir) / "config.json") as f:
        return json.load(f)["stub"]


# Curba de invatare: % sosiri in functie de episod
def plot_learning_curve(run_dirs, out):
    # mai multe foldere = etapele antrenarii, puse una dupa alta
    title = "Curba de învățare"
    start = 0
    plt.figure(figsize=(10, 4))
    for run_dir in run_dirs:
        values = pd.read_csv(Path(run_dir) / "metrics.csv")["arrival_rate"]
        episodes = np.arange(start, start + len(values))
        moving_avg = values.rolling(MA_WINDOW).mean()
        plt.plot(episodes, values, color=COLORS[0], alpha=0.3)
        plt.plot(episodes, moving_avg, color=COLORS[1], linewidth=2.5)
        plt.text(start + len(values) / 2, 104, Path(run_dir).name, ha="center", fontsize=9)
        start += len(values)
        if run_dir != run_dirs[-1]:
            plt.axvline(start, color="gray", linestyle=":")
        if is_stub(run_dir):
            title = "Curba de învățare [STUB, agent aleator]"

    plt.title(title, pad=20)
    plt.xlabel("Episod")
    plt.ylabel("Trenuri ajunse (%)")
    plt.ylim(0, 102)
    plt.grid(alpha=0.3)
    plt.legend(["Episod", f"Media pe {MA_WINDOW} de episoade"], loc="upper left", bbox_to_anchor=(1, 1))
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Salvat: {out}")


# Ablation: bara = media pe seed-uri, punct = un seed
def plot_ablation(level_dir, out):
    title = "Ablation: medie pe seed-uri"
    results = []
    for path in Path(level_dir).glob("*/eval.json"):
        with open(path) as f:
            results.append(json.load(f))
        if is_stub(path.parent):
            title = "Ablation: medie pe seed-uri [STUB, agent aleator]"
    df = pd.DataFrame(results)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for variant in ABLATION_VARIANTS:
        runs = df[df["variant"] == variant]
        if len(runs) == 0:
            continue
        bars = axes[0].bar(variant, runs["completion_rate"].mean(), color=COLORS[0], width=0.5)
        axes[0].bar_label(bars, fmt="%.1f", label_type="center", color="white")
        axes[0].scatter(runs["variant"], runs["completion_rate"], color=COLORS[1], zorder=3)
        bars = axes[1].bar(variant, runs["deadlock_rate"].mean(), color=COLORS[0], width=0.5)
        axes[1].bar_label(bars, fmt="%.1f", label_type="center", color="white")
        axes[1].scatter(runs["variant"], runs["deadlock_rate"], color=COLORS[1], zorder=3)

    axes[0].set_ylabel("Trenuri ajunse (%)")
    axes[1].set_ylabel("Episoade cu deadlock (%)")
    for ax in axes:
        ax.set_ylim(0, 105)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
    fig.suptitle(title + " (punct = un seed)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Salvat: {out}")


# Agentii din results.json, pe niveluri
def plot_results(results_path, out):
    df = pd.read_json(results_path)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    metrics = ["completion_rate", "deadlock_rate"]
    labels = ["Trenuri ajunse (%)", "Episoade cu deadlock (%)"]
    for ax, metric, label in zip(axes, metrics, labels):
        # un rand pe nivel, o coloana pe agent
        table = df.pivot(index="level", columns="agent", values=metric)[df["agent"].unique()]
        table.plot.bar(ax=ax, color=COLORS, width=0.8, rot=0, legend=False)
        for bars in ax.containers:
            ax.bar_label(bars, fmt="%.0f", fontsize=8)
        ax.set_xlabel("Nivel")
        ax.set_ylabel(label)
        ax.set_ylim(0, 108)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
    axes[1].legend(loc="upper left", bbox_to_anchor=(1, 1))
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Salvat: {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["learning", "ablation", "results"])
    parser.add_argument("paths", nargs="*", help="learning: folderele rularilor; ablation: folderul nivelului")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    if args.kind != "results" and len(args.paths) == 0:
        parser.error("lipsesc folderele cu rulari")
    out = args.out
    if out is None:
        out = FIG_DIR / f"{args.kind}.png"

    if args.kind == "learning":
        plot_learning_curve(args.paths, out)
    elif args.kind == "ablation":
        plot_ablation(args.paths[0], out)
    else:
        plot_results(ROOT / "results.json", out)
