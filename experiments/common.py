import json
import sys
from pathlib import Path

from flatland.envs.step_utils.states import TrainState

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from envs.make_env import create_flatland_env
from eval.evaluate import evaluate, get_deadlocked_trains
from obs.observation import normalize_obs, valid_actions

# Legatura cu train.py (iulia)
# train.py trebuie sa aiba:
#   train(cfg, logger, init_model=None) -> calea modelului salvat
#   load_agent(path, cfg) -> agent cu act(obs, mask, eps)
# (detalii in experiments/README.md)


# stub = inlocuitor cu actiuni random, pana e gata train.py
def load_train_module(stub):
    if stub:
        import experiments.stub_train as module
    else:
        import train as module
    return module


def runs_root(stub):
    # rularile cu stub stau separat, ca sa nu ajunga din greseala in raport
    if stub:
        return ROOT / "runs_stub"
    return ROOT / "runs"


# evaluate() cere actiuni pentru toate trenurile, iar DQN-ul alege pentru un singur tren
class PolicyAdapter:
    def __init__(self, agent):
        self.agent = agent
        self.env = None

    def select_action(self, obs, info):
        actions = {}
        for train in range(self.env.get_num_agents()):
            if info["action_required"][train]:
                state = normalize_obs(obs[train])
                mask = valid_actions(self.env, train)
                actions[train] = int(self.agent.act(state, mask, 0.0))     # epsilon = 0, fara explorare
            else:
                actions[train] = 0
        return actions


def episode_results(env):
    # se apeleaza la finalul episodului
    done = 0
    for agent in env.agents:
        if agent.state == TrainState.DONE:
            done += 1
    arrival_rate = 100 * done / env.get_num_agents()
    deadlock = len(get_deadlocked_trains(env)) > 0
    return arrival_rate, deadlock


def run_episode(policy, env_config, seed):
    env = create_flatland_env(seed=seed, **env_config) # ** despacheteaza dict
    obs, info = env.reset(regenerate_rail=True, regenerate_schedule=True)
    policy.env = env
    done = False
    while not done:
        actions = policy.select_action(obs, info)
        obs, rewards, dones, info = env.step(actions)
        done = dones["__all__"]
    return episode_results(env)


def mean_arrival(policy, env_config, seeds):
    total = 0
    for seed in seeds:
        arrival_rate, deadlock = run_episode(policy, env_config, seed)
        total += arrival_rate
    return total / len(seeds)


# train + eval

def train_run(name, config, stub, init_model=None):
    from experiments.logger import RunLogger    # aici, ca GIF-urile sa mearga si fara TensorFlow
    module = load_train_module(stub)

    saved_config = config.copy()
    saved_config["init_model"] = init_model
    saved_config["stub"] = stub
    logger = RunLogger(runs_root(stub) / name, saved_config)

    model_path = module.train(config, logger, init_model)
    logger.close()

    agent = module.load_agent(model_path, config)
    return str(model_path), PolicyAdapter(agent)


def train_and_evaluate(name, config, stub, init_model=None, test_seeds=None):
    # evaluarea finala foloseste evaluate() si seed-urile de test facute de eva
    result_path = runs_root(stub) / name / "eval.json"
    if result_path.exists():
        print(f"[{name}] deja evaluat, sar peste")
        with open(result_path) as f:
            return json.load(f)

    model_path, policy = train_run(name, config, stub, init_model)
    result = evaluate(policy, config["level"], test_seeds)
    result["variant"] = config["variant"]
    result["seed"] = config["seed"]
    with open(result_path, "w") as f:
        json.dump(result, f, indent=4)
    print(f"[{name}] sosiri: {result['completion_rate']:.1f}% | deadlock: {result['deadlock_rate']:.1f}%")
    return result
