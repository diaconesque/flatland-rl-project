# STUB pentru train.py: agentul alege la intamplare o actiune valida si NU invata nimic.
# Il folosim doar ca sa verificam restul codului pana e gata DQN-ul.
import json

import numpy as np

from envs.make_env import create_flatland_env
from experiments.common import PolicyAdapter, episode_results
from experiments.configs import train_env_seed


class StubAgent:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def act(self, obs, mask, eps):
        valid = np.where(mask)[0]
        return self.rng.choice(valid)


def load_agent(path, cfg):
    return StubAgent(cfg["seed"])


def train(cfg, logger, init_model=None):
    policy = PolicyAdapter(StubAgent(cfg["seed"]))
    env_steps = 0
    episode = 0

    while env_steps < cfg["total_steps"]:
        env = create_flatland_env(seed=train_env_seed(cfg["seed"], episode), **cfg["env"])
        obs, info = env.reset(regenerate_rail=True, regenerate_schedule=True)
        policy.env = env
        total_reward = 0
        done = False

        while not done:
            actions = policy.select_action(obs, info)
            obs, rewards, dones, info = env.step(actions)
            total_reward += sum(rewards.values())
            env_steps += 1
            done = dones["__all__"]
            # aici un agent real ar salva tranzitia si ar invata

        arrival_rate, deadlock = episode_results(env)
        logger.log_episode(episode, env_steps, arrival_rate, total_reward, deadlock, epsilon=1.0)
        episode += 1

    path = logger.run_dir / "model.json"
    with open(path, "w") as f:
        json.dump({"stub": True}, f)
    return path
