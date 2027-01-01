import json
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))
import experiments.common as common
from envs.make_env import LEVELS
from eval.evaluate import TEST_SEEDS
from experiments.ablation import run_ablation
from experiments.configs import ABLATION_VARIANTS, VALIDATION_SEEDS, VARIANTS, make_config, train_env_seed
from experiments.curriculum import run_curriculum
from experiments.logger import RunLogger
from experiments.plots import plot_ablation, plot_learning_curve


def test_configs(tmp):
    # fiecare varianta de ablation difera de DQN-ul imbunatatit printr-un singur parametru
    full = VARIANTS["dqn_imbunatatit"]
    for name in ABLATION_VARIANTS[1:]:
        differences = 0
        for key in full:
            if full[key] != VARIANTS[name][key]:
                differences += 1
        assert differences == 1, name
    assert make_config("fara_shaping", LEVELS[2], 10, 0)["reward"]["use_shaping"] == False
    assert make_config("dqn_imbunatatit", LEVELS[2], 10, 0)["reward"]["use_shaping"] == True
    assert LEVELS[1]["trains"] == 3     # etapa cu 1 tren nu modifica nivelul 1


def test_seeds(tmp):
    # hartile de antrenare, validare si test sunt diferite
    test = set()
    for level in TEST_SEEDS:
        test.update(TEST_SEEDS[level])
    val = set(VALIDATION_SEEDS)
    train = set()
    for run_seed in range(5):
        for episode in range(20_000):
            train.add(train_env_seed(run_seed, episode))
    assert len(train) == 5 * 20_000
    assert test.isdisjoint(train)
    assert test.isdisjoint(val)
    assert train.isdisjoint(val)


def test_logger(tmp):
    config = make_config("dqn_clasic", LEVELS[1], 10, seed=3, level=1)
    logger = RunLogger(tmp / "log", config)
    logger.log_episode(0, 40, arrival_rate=100.0, reward=-2.0, deadlock=False, epsilon=0.5, loss=0.1)
    logger.close()

    with open(tmp / "log" / "config.json") as f:
        saved = json.load(f)
    assert saved["seed"] == 3
    assert saved["level"] == 1
    assert saved["gamma"] == 0.99
    metrics = pd.read_csv(tmp / "log" / "metrics.csv")
    assert len(metrics) == 1
    assert metrics["arrival_rate"][0] == 100
    assert len(list((tmp / "log" / "tb").glob("events*"))) > 0

    # a doua rulare in acelasi folder trebuie refuzata
    refused = False
    try:
        RunLogger(tmp / "log", config)
    except FileExistsError:
        refused = True
    assert refused


def test_curriculum(tmp):
    # agentul random nu trece de prag, deci se opreste la prima etapa
    model, history = run_curriculum("dqn_clasic", 0, stub=True, total_steps=60, val_seeds=VALIDATION_SEEDS[:5])
    assert len(history) == 1

    # cu force trece prin toate, iar fiecare etapa porneste de la modelul anterior
    model, history = run_curriculum("dqn_clasic", 1, stub=True, total_steps=60, force=True, val_seeds=VALIDATION_SEEDS[:2])
    assert len(history) == 3
    folder = tmp / "curriculum" / "dqn_clasic_s1"
    stages = [folder / "1_1_tren", folder / "2_3_trenuri", folder / "3_5_trenuri"]
    init_models = []
    for stage in stages:
        with open(stage / "config.json") as f:
            init_models.append(json.load(f)["init_model"])
    assert init_models[0] is None
    assert "1_1_tren" in init_models[1]
    assert "2_3_trenuri" in init_models[2]

    plot_learning_curve(stages, tmp / "learning.png")
    assert (tmp / "learning.png").exists()


def test_ablation(tmp):
    variants = ["dqn_imbunatatit", "fara_per"]
    first = run_ablation(variants, [0], level=1, total_steps=60, stub=True, test_seeds=TEST_SEEDS[1][:2])
    # a doua oara se citesc rezultatele salvate
    second = run_ablation(variants, [0], level=1, total_steps=60, stub=True, test_seeds=TEST_SEEDS[1][:2])
    assert first == second
    assert 0 <= first[0]["completion_rate"] <= 100

    plot_ablation(tmp / "nivel1", tmp / "ablation.png")
    assert (tmp / "ablation.png").exists()


TESTS = {
    "configs": test_configs,
    "seeds": test_seeds,
    "logger": test_logger,
    "curriculum": test_curriculum,
    "ablation": test_ablation,
}

if __name__ == "__main__":
    # fara argumente ruleaza toate testele; altfel doar cele cerute
    names = sys.argv[1:]
    if len(names) == 0:
        names = list(TESTS)

    with tempfile.TemporaryDirectory() as folder:
        def temp_root(stub):
            return Path(folder)
        common.runs_root = temp_root    # testele nu scriu in runs/

        for name in names:
            TESTS[name](Path(folder))
            print(f"[OK] {name}")
