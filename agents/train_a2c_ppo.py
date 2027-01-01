import argparse
import json
import sys
import time
from pathlib import Path

project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.append(project_root)

import numpy as np
from flatland.envs.rail_env import RailEnv
from flatland.envs.rail_grid_transition_map import RailGridTransitionMap
from flatland.envs.step_utils.states import TrainState
from tensorflow import keras

from agents.a2c_ppo import A2CPPOAgent, A2CPPOConfig
from envs.make_env import create_flatland_env
from eval.evaluate import evaluate
from experiments.common import PolicyAdapter, episode_results, mean_arrival
from experiments.configs import PLAN, VALIDATION_SEEDS, train_env_seed
from experiments.logger import RunLogger
from obs.observation import normalize_obs, valid_actions
from rewards.shaping import get_deadlocked_trains, get_reward_config, shape_reward

STAGE_LEVELS = {
    "1_tren": None,
    "3_trenuri": 1,
    "5_trenuri": 2,
}

ALGO_DEFAULTS = {
    "a2c": {
        "use_ppo": False,
        "rollout_steps": 32,
        "reward_scale": 0.1,
        "lr": 3e-4,
        "gamma": 0.99,
        "use_shaping": True,
    },
    "ppo": {
        "use_ppo": True,
        "rollout_steps": 256,
        "reward_scale": 0.1,
        "lr": 3e-4,
        "gamma": 0.99,
        "clip_eps": 0.2,
        "ppo_epochs": 4,
        "minibatch_size": 64,
        "use_shaping": True,
    },
    "ppo_fara_shaping": {
        "use_ppo": True,
        "rollout_steps": 256,
        "reward_scale": 0.1,
        "lr": 3e-4,
        "gamma": 0.99,
        "clip_eps": 0.2,
        "ppo_epochs": 4,
        "minibatch_size": 64,
        "use_shaping": False,
    },
}

BRANCH_STARTS = (12, 72, 132, 192) # L, F, R, B (noduri de adancime 1)
NO_PATH_VAL = 1.5 # > 1 ca inf sa nu se confunde cu -1 sau cu distante >= 100

def preprocess_obs(obs_vec: np.ndarray) -> np.ndarray:
    # pt nodurile existente, inf la offset 5 si 6 devine 1.5
    # pt l, f, r, b inlocuiesc offset 6 cu distanta totala de la tren pana la tinta
    
    obs = np.asarray(obs_vec, dtype = np.float32)
    out = obs.copy()

    # inf (-1.0) -> 1.5 doar pe offset 5 si 6, doar pe noduri existente
    for node_idx in range(21):
        base = node_idx * 12
        if obs[base + 10] >= 0.0:
            if obs[base + 5] < 0.0:
                out[base + 5] = NO_PATH_VAL
            if obs[base + 6] < 0.0:
                out[base + 6] = NO_PATH_VAL

    # distanta totala de la tren pana la tinta pe L, F, R, B (in offset 6)
    for base in BRANCH_STARTS:
        if obs[base + 10] >= 0.0:
            d0 = float(obs[base + 0])  # dist_own_target_encountered
            d5 = float(obs[base + 5])  # dist_to_next_branch
            d6 = float(obs[base + 6])  # dist_min_to_target
            if d0 >= 0.0:
                out[base + 6] = 0.5 * d0
            elif d5 >= 0.0 and d6 >= 0.0:
                out[base + 6] = 0.5 * (d5 + d6)
            else:
                out[base + 6] = NO_PATH_VAL

    fin = [b for b in BRANCH_STARTS if obs[b + 10] >= 0.0 and out[b + 6] < NO_PATH_VAL]
    if fin:
        d_min = min(out[b + 6] for b in fin)
        for b in fin:
            out[b + 6] = min((out[b + 6] - d_min) * 10.0, NO_PATH_VAL)  # 1.0 = 20 celule in plus
    return out

def free_old_maps() -> None:
    # goleste cache urile interne din flatland ca sa nu se umple ram ul la rulari lungi
    for cls in RailEnv.__mro__ + RailGridTransitionMap.__mro__:
        for function in vars(cls).values():
            if hasattr(function, "cache_clear"):
                function.cache_clear()


def make_a2c_ppo_config(variant: str, env_config: dict, total_steps: int, seed: int, level: int | None = None) -> dict:
    # construiesc dict ul cfg compatibil cu RunLogger, PolicyAdapter si evaluate()
    cfg = ALGO_DEFAULTS[variant].copy()
    cfg["variant"] = variant
    cfg["level"] = level
    cfg["seed"] = seed
    cfg["total_steps"] = total_steps
    cfg["env"] = env_config.copy()
    cfg["reward"] = get_reward_config(use_shaping = cfg["use_shaping"])
    return cfg


def build_agent_config(cfg: dict) -> A2CPPOConfig:
    # transforma dict ul intr-un A2CPPOConfig pentru A2CPPOAgent
    kwargs = {
        "use_ppo": bool(cfg["use_ppo"]),
        "rollout_steps": int(cfg["rollout_steps"]),
        "reward_scale": float(cfg.get("reward_scale", 0.1)),
        "learning_rate": float(cfg.get("lr", 3e-4)),
        "gamma": float(cfg.get("gamma", 0.99)),
        "seed": int(cfg["seed"]),
    }
    if cfg["use_ppo"]:
        kwargs["clip_eps"] = float(cfg.get("clip_eps", 0.2))
        kwargs["ppo_epochs"] = int(cfg.get("ppo_epochs", 4))
        kwargs["minibatch_size"] = int(cfg.get("minibatch_size", 64))
    return A2CPPOConfig(**kwargs)


class EvalAgentWrapper:
    # wrapper peste A2CPPOAgent compatibil cu PolicyAdapter

    def __init__(self, agent: A2CPPOAgent) -> None:
        self.agent = agent

    def act(self, obs_vec: np.ndarray, action_mask: np.ndarray, eps: float = 0.0) -> int:
        deterministic = eps == 0.0
        obs_proc = preprocess_obs(obs_vec)
        action, _ = self.agent.act(obs_proc, action_mask, deterministic = deterministic)
        return int(action)


def load_agent(path: str | Path, cfg: dict) -> EvalAgentWrapper:
    # incarca greutatile salvate intr un agent compatibil cu PolicyAdapter
    agent = A2CPPOAgent(build_agent_config(cfg))
    agent.load(path)
    return EvalAgentWrapper(agent)


def train(cfg: dict, logger: RunLogger, init_model: str | Path | None = None) -> Path:
    keras.utils.set_random_seed(int(cfg["seed"]))
    agent = A2CPPOAgent(build_agent_config(cfg))

    if init_model is not None:
        agent.load(init_model)
        print(f"Greutati incarcate din: {init_model}", flush = True)

    env_steps = 0
    episode = 0
    recent_arrivals: list[float] = []
    zero_obs: np.ndarray | None = None

    while env_steps < cfg["total_steps"]:
        env = create_flatland_env(
            seed=train_env_seed(cfg["seed"], episode), **cfg["env"]
        )
        obs, info = env.reset(regenerate_rail = True, regenerate_schedule = True)
        handles = range(env.get_num_agents())
        prev_deadlocked: set = set()
        ep_raw_reward = 0.0
        ep_losses: list[float] = []
        over = False

        while not over:
            was_done = {h: env.agents[h].state == TrainState.DONE for h in handles}
            actions = {}

            for h in handles:
                if info["action_required"].get(h, False) and not was_done[h]:
                    obs_vec = preprocess_obs(normalize_obs(obs[h]))
                    if zero_obs is None:
                        zero_obs = np.zeros_like(obs_vec)
                    mask = valid_actions(env, h)
                    action, log_prob = agent.act(obs_vec, mask, deterministic = False)
                    agent.buffer.start_transition(h, obs_vec, mask, action, log_prob)
                    actions[h] = action
                else:
                    actions[h] = 0

            next_obs, raw_rewards, dones, next_info = env.step(actions)
            curr_deadlocked = get_deadlocked_trains(env)
            over = bool(dones.get("__all__", False))
            env_steps += 1
            ep_raw_reward += float(sum(raw_rewards.values()))

            for h in handles:
                if not agent.buffer.has_pending(h):
                    continue

                shaped_r = shape_reward(
                    env,
                    h,
                    raw_rewards[h],
                    next_info,
                    config = cfg["reward"],
                    deadlocked_trains = curr_deadlocked,
                    was_done = was_done[h],
                    prev_deadlocked = prev_deadlocked,
                )
                agent.buffer.add_reward(h, shaped_r)

                done_h = bool(
                    dones.get(h, False)
                    or env.agents[h].state == TrainState.DONE
                    or over
                )
                need_next_action = bool(next_info["action_required"].get(h, False))
                if done_h or need_next_action:
                    next_obs_vec = (zero_obs if done_h else preprocess_obs(normalize_obs(next_obs[h])))
                    agent.buffer.finish_transition(h, next_obs_vec, done = done_h)

            if len(agent.buffer) >= agent.cfg.rollout_steps:
                metrics = agent.update()
                ep_losses.append(metrics["total_loss"])

            obs, info = next_obs, next_info
            prev_deadlocked = curr_deadlocked

        agent.buffer.pending.clear()
        arrival_rate, deadlock = episode_results(env)
        mean_loss = float(np.mean(ep_losses)) if ep_losses else None
        logger.log_episode(episode, env_steps, arrival_rate, ep_raw_reward, deadlock, None, mean_loss)

        free_old_maps()
        episode += 1
        recent_arrivals.append(arrival_rate)

        if episode % 25 == 0:
            print(
                f"[{cfg['variant']}] ep {episode:4d} | pasi {env_steps:7d}/{cfg['total_steps']} | "
                f"sosiri (25 ep): {np.mean(recent_arrivals[-25:]):5.1f}% | "
                f"R_raw: {ep_raw_reward:6.1f} | loss: {mean_loss}",
                flush = True,
            )

    if len(agent.buffer) > 0:
        agent.update()

    save_path = logger.run_dir / "model"
    agent.save(save_path)
    return save_path


def run_curriculum(variant: str, seed: int = 42, smoke: bool = False, ignore_threshold: bool = False, start_from: str | None = None, only_stage: str | None = None) -> None:
    # ruleaza etapele din experiments/configs.py (1_tren -> 3_trenuri -> 5_trenuri)
    runs_base = Path(project_root) / ("runs_stub" if smoke else "runs")
    prev_model: str | None = start_from

    for stage in PLAN:
        name = stage["name"]
        if only_stage is not None and name != only_stage:
            continue

        total_steps = 3_000 if smoke else stage["total_steps"]
        level = STAGE_LEVELS[name]
        run_name = f"{variant}_{name}_s{seed}"
        run_dir = runs_base / run_name

        if (run_dir / "metrics.csv").exists():
            model_dir = run_dir / "model"
            print(f"[{run_name}] exista deja, sar peste antrenare (model: {model_dir}).")
            prev_model = str(model_dir)
            continue

        cfg = make_a2c_ppo_config(variant, stage["env"], total_steps, seed, level = level)
        saved_cfg = cfg.copy()
        saved_cfg["init_model"] = prev_model
        saved_cfg["smoke"] = smoke

        print(f"\n=== {run_name} ({total_steps} pași) ===", flush = True)
        t0 = time.time()
        logger = RunLogger(run_dir, saved_cfg)
        model_path = train(cfg, logger, init_model = prev_model)
        logger.close()
        train_min = (time.time() - t0) / 60.0
        print(f"[{run_name}] Antrenare terminata in {train_min:.1f} min -> {model_path}")

        policy = PolicyAdapter(load_agent(model_path, cfg))
        prev_model = str(model_path)

        if level is None:
            val_seeds = VALIDATION_SEEDS[:5] if smoke else VALIDATION_SEEDS
            val_rate = mean_arrival(policy, stage["env"], val_seeds)
            val_result = {
                "stage": name,
                "variant": variant,
                "seed": seed,
                "validation_arrival_rate": float(val_rate),
                "num_seeds": len(val_seeds),
            }
            with open(run_dir / "val.json", "w") as f:
                json.dump(val_result, f, indent = 4)
            print(
                f"[{run_name}] Validare ({len(val_seeds)} seed-uri): "
                f"{val_rate:.1f}% (prag: {stage['min_arrival']}%)"
            )
            if not smoke and not ignore_threshold and val_rate < stage["min_arrival"]:
                print(
                    f"[{run_name}] Sub pragul de {stage['min_arrival']}%. "
                    "Opresc curriculum-ul"
                )
                break
        else:
            eval_seeds = list(range(10_000, 10_005)) if smoke else None
            t1 = time.time()
            result = evaluate(policy, level, seeds = eval_seeds)
            result["variant"] = variant
            result["seed"] = seed
            result["agent"] = variant
            result["eval_time_sec"] = round(time.time() - t1, 2)
            with open(run_dir / "eval.json", "w") as f:
                json.dump(result, f, indent = 4)
            print(
                f"[{run_name}] Test nivel {level}: "
                f"sosiri={result['completion_rate']:.1f}% | "
                f"R_norm={result['normalized_reward']:.3f} | "
                f"deadlock={result['deadlock_rate']:.1f}%"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--variant", choices = list(ALGO_DEFAULTS.keys()), default = "ppo"
    )
    parser.add_argument("--seed", type = int, default = 42)
    parser.add_argument("--smoke", action = "store_true")
    parser.add_argument("--ignore-threshold", action = "store_true")
    parser.add_argument("--start-from", type = str, default = None)
    parser.add_argument("--only-stage", choices = list(STAGE_LEVELS.keys()), default = None)
    args = parser.parse_args()

    run_curriculum(
        variant = args.variant,
        seed = args.seed,
        smoke = args.smoke,
        ignore_threshold = args.ignore_threshold,
        start_from = args.start_from,
        only_stage = args.only_stage,
    )
