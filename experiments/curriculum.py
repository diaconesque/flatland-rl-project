import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from experiments.common import mean_arrival, train_run
from experiments.configs import CURRICULUM, VALIDATION_SEEDS, VARIANTS, make_config


def run_curriculum(variant, seed, stub=False, total_steps=None, force=False, val_seeds=VALIDATION_SEEDS):
    # fiecare etapa porneste de la modelul etapei anterioare
    model_path, history = None, []
    for i, stage in enumerate(CURRICULUM, start=1):
        cfg = make_config(variant, stage["env"], total_steps or stage["total_steps"], seed)
        name = f"curriculum/{variant}_s{seed}/{i}_{stage['name']}"
        print(f"\n=== Etapa {i}: {stage['name']} ({cfg['total_steps']} pasi) ===")
        model_path, policy = train_run(name, cfg, stub, init_model=model_path)

        # verificare fara explorare, pe seed-uri de validare (nu pe cele de test)
        arrival = mean_arrival(policy, stage["env"], val_seeds)
        history.append((stage["name"], arrival))
        print(f"Sosiri pe validare: {arrival:.1f}% | model: {model_path}")

        if stage["min_arrival"] is not None and arrival < stage["min_arrival"] and not force:
            print(f"Sub pragul de {stage['min_arrival']:.0f}%, ma opresc (--force ca sa continui oricum)")
            break
    return model_path, history


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=VARIANTS, default="dqn_imbunatatit")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=None, help="buget pe etapa (implicit cel din configs.py)")
    parser.add_argument("--force", action="store_true", help="continua chiar daca pragul etapei nu e atins")
    parser.add_argument("--stub", action="store_true", help="agent aleator, doar pentru verificarea scriptului")
    args = parser.parse_args()
    run_curriculum(args.variant, args.seed, args.stub, args.steps, args.force)
