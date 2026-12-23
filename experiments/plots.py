import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))
from experiments.configs import ABLATION_VARIANTS

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "report" / "figuri"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#666666"
MA_WINDOW = 20      # ca in laborator


def _save(fig, out):
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Salvat: {out}")


def _clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)


def _stub_suffix(run_dirs):
    stub = any(json.loads((Path(d) / "config.json").read_text(encoding="utf-8"))["stub"] for d in run_dirs)
    return " [STUB, agent aleator]" if stub else ""


# ============================================================
# Curba de invatare: % sosiri in functie de episod
# ============================================================

def plot_learning_curve(run_dirs, out, title="Curba de învățare"):
    # mai multe foldere = etapele unui curriculum, puse una dupa alta
    fig, ax = plt.subplots(figsize=(10, 4))
    start = 0
    for i, run_dir in enumerate(run_dirs):
        values = pd.read_csv(Path(run_dir) / "metrics.csv")["arrival_rate"].to_numpy()
        episodes = np.arange(start, start + len(values))
        ax.plot(episodes, values, color=BLUE, alpha=0.3, linewidth=1, label="Episod" if i == 0 else None)
        if len(values) >= MA_WINDOW:
            # media mobila se calculeaza separat pe fiecare etapa
            ma = np.convolve(values, np.ones(MA_WINDOW) / MA_WINDOW, mode="valid")
            ax.plot(episodes[MA_WINDOW - 1:], ma, color=ORANGE, linewidth=2.5,
                    label=f"Media pe {MA_WINDOW} de episoade" if i == 0 else None)
        if len(run_dirs) > 1:
            if i > 0:
                ax.axvline(start, color=GRAY, linestyle=":", linewidth=1)
            ax.text(start + len(values) / 2, 104, Path(run_dir).name, ha="center", color=GRAY, fontsize=9)
        start += len(values)
    ax.set_title(title + _stub_suffix(run_dirs), pad=16)
    ax.set_xlabel("Episod")
    ax.set_ylabel("Trenuri ajunse (%)")
    ax.set_ylim(0, 102)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    _clean(ax)
    _save(fig, out)


# ============================================================
# Ablation: media pe seed-uri + fiecare seed ca punct
# ============================================================

def plot_ablation(level_dir, out):
    runs = [p.parent for p in sorted(Path(level_dir).glob("*/eval.json"))]
    if not runs:
        raise SystemExit(f"Nu exista eval.json in {level_dir}")
    df = pd.DataFrame([json.loads((r / "eval.json").read_text(encoding="utf-8")) for r in runs])
    names = [v for v in ABLATION_VARIANTS if v in set(df["variant"])]

    fig, axes = plt.subplots(1, 2, figsize=(11, 0.6 * len(names) + 1.6), sharey=True)
    for ax, metric, label in zip(axes, ["completion_rate", "deadlock_rate"],
                                 ["Trenuri ajunse (%)", "Episoade cu deadlock (%)"]):
        for y, name in enumerate(names):
            values = df.loc[df["variant"] == name, metric]
            ax.barh(y, values.mean(), height=0.5, color=BLUE)
            ax.scatter(values, [y] * len(values), s=36, color=ORANGE, edgecolor="white", zorder=3,
                       label="un seed" if y == 0 else None)
            ax.text(max(values.max(), values.mean()) + 3, y, f"{values.mean():.1f}", va="center")
        ax.set_yticks(range(len(names)), names)
        ax.set_xlim(0, 112)
        ax.set_xlabel(label)
        ax.grid(True, axis="x", alpha=0.3)
        _clean(ax)
    axes[0].invert_yaxis()
    axes[1].legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    fig.suptitle("Ablation: medie pe seed-uri" + _stub_suffix(runs))
    fig.tight_layout()
    _save(fig, out)


# ============================================================
# Agentii din results.json, pe niveluri
# ============================================================

def plot_results(results_path, out):
    df = pd.DataFrame(json.loads(Path(results_path).read_text(encoding="utf-8")))
    agents = list(df["agent"].unique())
    palette = [BLUE, ORANGE, "#00b894", "#f2a600", "#ee7fac", "#008a17"]   # ordine fixa, max 6 agenti
    levels = sorted(df["level"].unique())
    width = 0.8 / len(agents)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, metric, label in zip(axes, ["completion_rate", "deadlock_rate"],
                                 ["Trenuri ajunse (%)", "Episoade cu deadlock (%)"]):
        for i, agent in enumerate(agents):
            values = df[df["agent"] == agent].set_index("level")[metric].reindex(levels)
            x = np.arange(len(levels)) + (i - (len(agents) - 1) / 2) * width
            bars = ax.bar(x, values, width * 0.94, color=palette[i], label=agent)
            ax.bar_label(bars, fmt="%.0f", fontsize=8, padding=2)
        ax.set_xticks(range(len(levels)), [f"Nivel {l}" for l in levels])
        ax.set_ylim(0, 108)
        ax.set_ylabel(label)
        ax.grid(True, axis="y", alpha=0.3)
        _clean(ax)
    axes[1].legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    fig.tight_layout()
    _save(fig, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["learning", "ablation", "results"])
    parser.add_argument("paths", nargs="*", help="learning: folderele rularilor; ablation: folderul nivelului")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    if args.kind != "results" and not args.paths:
        parser.error("lipsesc folderele cu rulari")
    out = args.out or FIG_DIR / f"{args.kind}.png"
    if args.kind == "learning":
        plot_learning_curve(args.paths, out)
    elif args.kind == "ablation":
        plot_ablation(args.paths[0], out)
    else:
        plot_results(args.paths[0] if args.paths else ROOT / "results.json", out)
