# STUB pentru train.py: agentul alege la intamplare o actiune valida si NU invata nimic.
# Exista doar ca sa pot verifica logging-ul, curriculum-ul si graficele pana e gata DQN-ul.
import json

import numpy as np

from envs.make_env import create_flatland_env
from experiments.common import episode_metrics
from experiments.configs import train_env_seed
from obs.observation import normalize_obs, valid_actions
from rewards.shaping import get_deadlocked_trains, shape_reward
from flatland.envs.step_utils.states import TrainState


class StubAgent:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.transitions = 0

    def act(self, obs, mask, eps):
        return int(self.rng.choice(np.flatnonzero(mask)))

    def step(self, transition):
        self.transitions += 1   # aici un agent real ar invata

    def save(self, path):
        path.write_text(json.dumps({"stub": True, "transitions": self.transitions}), encoding="utf-8")


def load_agent(path, cfg):
    return StubAgent(cfg["seed"])


def train(cfg, logger, init_model=None):
    agent = StubAgent(cfg["seed"])
    env_steps, episode = 0, 0

    while env_steps < cfg["total_steps"]:
        env = create_flatland_env(seed=train_env_seed(cfg["seed"], episode), **cfg["env"])
        obs, info = env.reset(regenerate_rail=True, regenerate_schedule=True)
        trains = range(env.get_num_agents())
        last = {}                               # ultima decizie a fiecarui tren: (stare, actiune)
        acc = {h: 0.0 for h in trains}          # recompensa stransa de la ultima decizie
        total_reward = 0.0
        was_done = {h: False for h in trains}
        prev_deadlocked = set()

        while True:
            actions = {}
            for h in trains:
                actions[h] = 0
                if info["action_required"][h]:
                    state = normalize_obs(obs[h])
                    if h in last:
                        agent.step((*last[h], acc[h], state, False))
                    actions[h] = agent.act(state, valid_actions(env, h), 1.0)
                    last[h], acc[h] = (state, actions[h]), 0.0

            obs, rewards, dones, info = env.step(actions)
            env_steps += 1
            deadlocked = get_deadlocked_trains(env)

            for h in trains:
                total_reward += rewards[h]
                acc[h] += shape_reward(env, h, rewards[h], info, cfg["reward"], deadlocked, was_done[h], prev_deadlocked)
                was_done[h] = env.agents[h].state == TrainState.DONE
            prev_deadlocked = deadlocked

            if dones["__all__"]:
                break

        for h in last:
            agent.step((*last[h], acc[h], normalize_obs(obs.get(h)), True))
        logger.log_episode(episode, env_steps, reward=total_reward, epsilon=1.0, **episode_metrics(env))
        episode += 1

    path = logger.run_dir / "model.json"
    agent.save(path)
    return path
