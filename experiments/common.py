import importlib
import json
import sys
from pathlib import Path

import numpy as np
from flatland.envs.step_utils.states import TrainState

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from envs.make_env import create_flatland_env
from eval.evaluate import evaluate, get_deadlocked_trains
from obs.observation import normalize_obs, valid_actions

# ============================================================
# Legatura cu train.py (persoana C)
# ============================================================
# train.py trebuie sa aiba:
#   train(cfg, logger, init_model=None) -> calea modelului salvat
#       cfg        = dict-ul din experiments/configs.make_config
#       logger     = RunLogger; se apeleaza logger.log_episode(...) la final de episod
#       init_model = modelul din etapa anterioara de curriculum (sau None)
#   load_agent(path, cfg) -> agent cu act(obs, mask, eps)


def load_train_module(stub):
    if stub:
        return importlib.import_module("experiments.stub_train")
    if not (ROOT / "train.py").exists():
        raise SystemExit("train.py nu exista inca (persoana C). Pentru a verifica doar scripturile, ruleaza cu --stub.")
    return importlib.import_module("train")


def runs_root(stub):
    # rularile cu agentul stub stau separat, ca sa nu ajunga din greseala in raport
    return ROOT / ("runs_stub" if stub else "runs")


# ============================================================
# Agent DQN -> interfata ceruta de evaluate()
# ============================================================

class PolicyAdapter:
    # evaluate() seteaza .env si apeleaza select_action(obs, info)
    def __init__(self, agent):
        self.agent = agent
        self.env = None

    def select_action(self, obs, info):
        actions = {}
        for h in range(self.env.get_num_agents()):
            if info["action_required"][h]:
                actions[h] = int(self.agent.act(normalize_obs(obs[h]), valid_actions(self.env, h), 0.0))
            else:
                actions[h] = 0
        return actions


# ============================================================
# Un episod
# ============================================================

def episode_metrics(env):
    # se apeleaza la finalul episodului
    done = sum(a.state == TrainState.DONE for a in env.agents)
    return {
        "arrival_rate": 100.0 * done / env.get_num_agents(),
        "deadlock": len(get_deadlocked_trains(env)) > 0,
    }


def run_episode(policy, env_cfg, seed, on_step=None):
    # policy.select_action(obs, info); on_step(env) se apeleaza dupa fiecare pas (pentru GIF)
    env = create_flatland_env(seed=seed, **env_cfg)
    obs, info = env.reset(regenerate_rail=True, regenerate_schedule=True)
    policy.env = env
    while True:
        obs, _, dones, info = env.step(policy.select_action(obs, info))
        if on_step is not None:
            on_step(env)
        if dones["__all__"]:
            return episode_metrics(env)


def mean_arrival(policy, env_cfg, seeds):
    return float(np.mean([run_episode(policy, env_cfg, s)["arrival_rate"] for s in seeds]))


# ============================================================
# Antrenare + evaluare pentru o rulare
# ============================================================

def train_run(name, cfg, stub, init_model=None):
    from experiments.logger import RunLogger    # importat aici ca GIF-urile sa nu incarce TensorFlow
    module = load_train_module(stub)
    logger = RunLogger(runs_root(stub) / name, {**cfg, "init_model": init_model, "stub": stub})
    try:
        model_path = module.train(cfg, logger, init_model=init_model)
    finally:
        logger.close()
    return str(model_path), PolicyAdapter(module.load_agent(model_path, cfg))


def train_and_evaluate(name, cfg, stub, init_model=None, test_seeds=None):
    # evaluarea finala foloseste evaluate() si seed-urile de test ale persoanei A
    result_path = runs_root(stub) / name / "eval.json"
    if result_path.exists():
        print(f"[{name}] deja evaluat, sar peste")
        return json.loads(result_path.read_text(encoding="utf-8"))

    _, policy = train_run(name, cfg, stub, init_model)
    result = evaluate(policy, cfg["level"], test_seeds)
    result.update(variant=cfg["variant"], seed=cfg["seed"])
    result_path.write_text(json.dumps(result, indent=4), encoding="utf-8")
    print(f"[{name}] sosiri: {result['completion_rate']:.1f}% | deadlock: {result['deadlock_rate']:.1f}%")
    return result
