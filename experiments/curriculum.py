import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from experiments.common import mean_arrival, train_run
from experiments.configs import PLAN, VALIDATION_SEEDS, VARIANTS, make_config


def run_curriculum(variant, seed, stub=False, total_steps=None, force=False, val_seeds=VALIDATION_SEEDS):
    # fiecare etapa porneste de la modelul etapei anterioare
    model_path = None
    history = []
    for i, stage in enumerate(PLAN, start=1):
        steps = total_steps
        if steps is None:
            steps = stage["total_steps"]

        print(f"\n=== Etapa {i}: {stage['name']} ({steps} pasi) ===")
        config = make_config(variant, stage["env"], steps, seed)
        name = f"curriculum/{variant}_s{seed}/{i}_{stage['name']}"
        model_path, policy = train_run(name, config, stub, model_path)

        # verificam pe hartile de validare (nu pe cele de test)
        arrival = mean_arrival(policy, stage["env"], val_seeds)
        history.append((stage["name"], arrival))
        print(f"Sosiri pe validare: {arrival:.1f}% | model: {model_path}")

        if arrival < stage["min_arrival"] and not force:
            print(f"Sub pragul de {stage['min_arrival']}%, ma opresc (--force ca sa continui oricum)")
            break
    return model_path, history


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=VARIANTS, default="dqn_imbunatatit")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=None, help="pasi pe etapa (implicit cei din configs.py)")
    parser.add_argument("--force", action="store_true", help="continua chiar daca pragul nu e atins")
    parser.add_argument("--stub", action="store_true", help="agent random, doar pentru verificarea codului")
    args = parser.parse_args()
    run_curriculum(args.variant, args.seed, args.stub, args.steps, args.force)
