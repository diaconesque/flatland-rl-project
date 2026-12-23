import csv
import json
import sys
import tempfile
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import experiments.common as common
from envs.make_env import LEVELS
from eval.evaluate import TEST_SEEDS
from experiments.ablation import run_ablation
from experiments.configs import (ABLATION_VARIANTS, BASE_CONFIG, IMPROVED, VALIDATION_SEEDS, VARIANTS,
                                 make_config, train_env_seed)
from experiments.curriculum import run_curriculum
from experiments.logger import RunLogger
from experiments.plots import plot_ablation, plot_learning_curve


def test_configs():
    # fiecare varianta de ablation difera de DQN-ul imbunatatit printr-un singur parametru
    full = {**BASE_CONFIG, **IMPROVED}
    for name in ABLATION_VARIANTS[1:]:
        other = {**BASE_CONFIG, **VARIANTS[name]}
        assert sum(full[k] != other[k] for k in full) == 1, name
    assert make_config("fara_shaping", LEVELS[2], 10, 0)["reward"]["use_shaping"] is False
    assert make_config("dqn_imbunatatit", LEVELS[2], 10, 0)["reward"]["use_shaping"] is True


def test_seeds():
    # antrenarea si validarea nu ating seed-urile de test
    test = {s for seeds in TEST_SEEDS.values() for s in seeds}
    train = {train_env_seed(r, e) for r in range(5) for e in range(20_000)}
    assert len(train) == 5 * 20_000
    assert not test & train and not test & set(VALIDATION_SEEDS) and not train & set(VALIDATION_SEEDS)


def test_logger(tmp):
    cfg = make_config("dqn_clasic", LEVELS[1], 10, seed=3, level=1)
    logger = RunLogger(tmp / "log", cfg)
    logger.log_episode(0, 40, arrival_rate=100.0, reward=-2.0, deadlock=False, epsilon=0.5, loss=0.1)
    logger.close()
    saved = json.loads((tmp / "log" / "config.json").read_text(encoding="utf-8"))
    assert saved["seed"] == 3 and saved["level"] == 1 and saved["gamma"] == 0.99
    with open(tmp / "log" / "metrics.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1 and float(rows[0]["arrival_rate"]) == 100.0
    assert list((tmp / "log" / "tb").glob("events*")), "lipsesc log-urile TensorBoard"
    try:
        RunLogger(tmp / "log", cfg)
        raise AssertionError("trebuia sa refuze suprascrierea")
    except FileExistsError:
        pass


def test_curriculum(tmp):
    # cu pragul activ, agentul aleator se opreste la prima etapa; cu force trece prin toate
    _, history = run_curriculum("dqn_clasic", 0, stub=True, total_steps=60, val_seeds=VALIDATION_SEEDS[:5])
    assert len(history) == 1, history
    _, history = run_curriculum("dqn_clasic", 1, stub=True, total_steps=60, force=True, val_seeds=VALIDATION_SEEDS[:2])
    assert [h[0] for h in history] == ["1_tren", "3_trenuri", "5_trenuri"]
    stages = sorted((tmp / "curriculum" / "dqn_clasic_s1").iterdir())
    init = [json.loads((s / "config.json").read_text(encoding="utf-8"))["init_model"] for s in stages]
    assert init[0] is None and "1_1_tren" in init[1] and "2_3_trenuri" in init[2]
    plot_learning_curve(stages, tmp / "learning.png")
    assert (tmp / "learning.png").stat().st_size > 0


def test_ablation(tmp):
    args = dict(variants=["dqn_imbunatatit", "fara_per"], seeds=[0], level=1, total_steps=60, stub=True, test_seeds=TEST_SEEDS[1][:2])
    first = run_ablation(**args)
    assert first == run_ablation(**args)     # a doua oara se citesc rezultatele salvate
    assert 0 <= first[0]["completion_rate"] <= 100
    plot_ablation(tmp / "nivel1", tmp / "ablation.png")
    assert (tmp / "ablation.png").stat().st_size > 0


TESTS = {
    "configs": lambda tmp: test_configs(),
    "seeds": lambda tmp: test_seeds(),
    "logger": test_logger,
    "curriculum": test_curriculum,
    "ablation": test_ablation,
}

if __name__ == "__main__":
    # fara argumente ruleaza tot; cu argumente doar testele cerute (se pot porni in paralel)
    names = sys.argv[1:] or list(TESTS)
    with tempfile.TemporaryDirectory() as d:
        common.runs_root = lambda stub: Path(d)     # testele nu scriu in runs/
        for name in names:
            TESTS[name](Path(d))
            print(f"[OK] {name}")
