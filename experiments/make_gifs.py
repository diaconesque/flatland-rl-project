import argparse
import json
import sys
from pathlib import Path

import numpy as np
from flatland.utils.rendertools import RenderTool
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))
from baselines.random_agent import random_policy
from baselines.shortest_path_agent import ShortestPathAgent
from envs.make_env import LEVELS, create_flatland_env
from experiments.common import PolicyAdapter, episode_results, load_train_module


class RandomAgent:
    def __init__(self):
        self.env = None

    def select_action(self, obs, info):
        return random_policy(info, self.env.get_num_agents())


def make_policy(name, model):
    if name == "random":
        return RandomAgent()
    if name == "shortest":
        return ShortestPathAgent(env=None)
    # model antrenat: config.json e in acelasi folder cu modelul
    with open(Path(model).parent / "config.json") as f:
        config = json.load(f)
    module = load_train_module(config["stub"])
    return PolicyAdapter(module.load_agent(model, config))


def make_gif(policy, level, seed, out):
    env = create_flatland_env(seed=seed, **LEVELS[level])
    obs, info = env.reset(regenerate_rail=True, regenerate_schedule=True)
    policy.env = env
    renderer = RenderTool(env, gl="PILSVG")
    frames = []
    done = False

    while not done:
        actions = policy.select_action(obs, info)
        obs, rewards, dones, info = env.step(actions)
        done = dones["__all__"]
        # salvam o imagine dupa fiecare pas
        img = renderer.render_env(show=False, show_observations=False, return_image=True)
        img = Image.fromarray(img[:, :, :3])
        img.thumbnail((500, 500))
        frames.append(img.quantize(256))

    # ultimul cadru sta mai mult, ca sa se vada cum s-a terminat episodul
    durations = [120] * len(frames)
    durations[-1] = 2000
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    arrival_rate, deadlock = episode_results(env)
    print(f"{out}: {len(frames)} cadre, sosiri {arrival_rate:.0f}%, deadlock: {deadlock}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", choices=["random", "shortest", "model"], required=True)
    parser.add_argument("--model", default=None)
    parser.add_argument("--level", type=int, choices=LEVELS, default=1)
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    if args.agent == "model" and args.model is None:
        parser.error("--agent model are nevoie de --model")
    out = args.out
    if out is None:
        out = ROOT / "report" / "figuri" / f"{args.agent}_nivel{args.level}.gif"

    np.random.seed(args.seed)
    policy = make_policy(args.agent, args.model)
    make_gif(policy, args.level, args.seed, out)
