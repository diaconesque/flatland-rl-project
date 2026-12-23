import argparse
import json
import sys
from pathlib import Path

import numpy as np
from flatland.utils.rendertools import RenderTool
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parent.parent))
from baselines.random_agent import random_policy
from baselines.shortest_path_agent import ShortestPathAgent
from envs.make_env import LEVELS
from experiments.common import PolicyAdapter, load_train_module, run_episode

ROOT = Path(__file__).resolve().parent.parent


class RandomAgent:
    env = None

    def select_action(self, obs, info):
        return random_policy(info, self.env.get_num_agents())


def make_policy(name, model):
    if name == "random":
        return RandomAgent()
    if name == "shortest":
        return ShortestPathAgent(env=None)
    # name == "model": config-ul rularii sta langa model
    cfg = json.loads((Path(model).parent / "config.json").read_text(encoding="utf-8"))
    return PolicyAdapter(load_train_module(cfg["stub"]).load_agent(model, cfg))


def make_gif(policy, level, seed, out, size=500, frame_ms=120):
    frames, renderer = [], None

    def on_step(env):
        nonlocal renderer
        if renderer is None:
            renderer = RenderTool(env, gl="PILSVG")
        img = renderer.render_env(show=False, show_observations=False, return_image=True)
        img = Image.fromarray(np.asarray(img)[..., :3])
        img.thumbnail((size, size))
        frames.append(img.quantize(256))

    metrics = run_episode(policy, LEVELS[level], seed, on_step)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    # ultimul cadru sta mai mult, ca sa se vada cum s-a terminat episodul
    durations = [frame_ms] * (len(frames) - 1) + [2000]
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    print(f"{out}: {len(frames)} cadre, sosiri {metrics['arrival_rate']:.0f}%, deadlock: {metrics['deadlock']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", choices=["random", "shortest", "model"], required=True)
    parser.add_argument("--model", default=None)
    parser.add_argument("--level", type=int, choices=LEVELS, default=1)
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    if args.agent == "model" and not args.model:
        parser.error("--agent model are nevoie de --model")
    np.random.seed(args.seed)   # random_policy foloseste generatorul global
    out = args.out or ROOT / "report" / "figuri" / f"{args.agent}_nivel{args.level}.gif"
    make_gif(make_policy(args.agent, args.model), args.level, args.seed, out)
