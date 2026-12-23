import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from envs.make_env import LEVELS
from experiments.common import train_and_evaluate
from experiments.configs import ABLATION_VARIANTS, make_config

# Ablation pe DQN-ul imbunatatit: PER vs buffer uniform, n = 3 vs n = 1, cu vs fara shaping.
# Cu --level 4 --variants dqn_imbunatatit se face rularea de pe nivelul 4.


def run_ablation(variants, seeds, level, total_steps, stub=False, init_model=None, test_seeds=None):
    results = []
    for seed in seeds:
        for variant in variants:
            config = make_config(variant, LEVELS[level], total_steps, seed, level)
            name = f"nivel{level}/{variant}_s{seed}"
            result = train_and_evaluate(name, config, stub, init_model, test_seeds)
            results.append(result)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="+", choices=ABLATION_VARIANTS, default=ABLATION_VARIANTS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--level", type=int, choices=LEVELS, default=2)
    parser.add_argument("--steps", type=int, default=200_000)
    parser.add_argument("--init-model", default=None, help="model de pornire, acelasi pentru toate variantele")
    parser.add_argument("--stub", action="store_true", help="agent random, doar pentru verificarea codului")
    args = parser.parse_args()
    run_ablation(args.variants, args.seeds, args.level, args.steps, args.stub, args.init_model)
