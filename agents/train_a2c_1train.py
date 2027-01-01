import sys
from pathlib import Path
import numpy as np

project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.append(project_root)

from flatland.envs.step_utils.states import TrainState
from agents.a2c_ppo import A2CPPOConfig, A2CPPOAgent
from envs.make_env import create_flatland_env
from obs.observation import normalize_obs, valid_actions
from rewards.shaping import get_deadlocked_trains, shape_reward

def filter_mask_for_moving(mask: np.ndarray) -> np.ndarray:
    # daca exista cel putin o actiune de miscare, dezactiveaza DO_NOTHING si STOP_MOVING
    filtered = np.asarray(mask, dtype = bool).copy()
    if np.any(filtered[1:4]):
        filtered[0] = False
        filtered[4] = False
    return filtered

def evaluate_agent(agent: A2CPPOAgent, env, num_episodes: int = 20) -> tuple[float, float, float]:
    # testez agentul cu politica determinista, fara explorare si fara update
    arrivals = 0
    total_rewards = []
    total_steps = []

    for _ in range(num_episodes):
        obs, info = env.reset(regenerate_rail = True, regenerate_schedule = True)
        prev_deadlocked = set()
        ep_reward = 0.0
        steps = 0

        while True:
            handles = range(env.get_num_agents())
            was_done = {h: env.agents[h].state == TrainState.DONE for h in handles}
            actions = {}

            for h in handles:
                if info["action_required"].get(h, False) and not was_done[h]:
                    obs_vec = normalize_obs(obs[h])
                    mask = filter_mask_for_moving(valid_actions(env, h))
                    action, _ = agent.act(obs_vec, mask, deterministic = True)
                    actions[h] = action
                else:
                    actions[h] = 0 # DO_NOTHING

            next_obs, raw_rewards, dones, next_info = env.step(actions)
            steps += 1
            current_deadlocked = get_deadlocked_trains(env)

            for h in handles:
                ep_reward += shape_reward(env, h, raw_rewards[h], next_info, deadlocked_trains = current_deadlocked, was_done = was_done[h], prev_deadlocked = prev_deadlocked)

            obs, info = next_obs, next_info
            prev_deadlocked = current_deadlocked
            if dones.get("__all__", False):
                break

        arrived = env.agents[0].state == TrainState.DONE
        arrivals += int(arrived)
        total_rewards.append(ep_reward)
        total_steps.append(steps)
    return (arrivals / num_episodes, float(np.mean(total_rewards)), float(np.mean(total_steps)))

def train_one_train(use_ppo: bool = False, num_episodes: int = 600, log_every: int = 50, save_dir: str | None = None) -> None:
    alg = "PPO" if use_ppo else "A2C"
    if save_dir is None:
        save_dir = "models/ppo_1train" if use_ppo else "models/a2c_1train"
    rollout_steps = 256 if use_ppo else 32
  
    cfg = A2CPPOConfig(use_ppo = use_ppo, rollout_steps = rollout_steps, reward_scale = 0.1)
    agent = A2CPPOAgent(cfg)
    env = create_flatland_env(width = 25, height = 25, trains = 1, stops = 2, malfunction_rate = 0.0, seed = cfg.seed)

    recent_arrivals, recent_rewards, recent_steps = [], [], []
    last_metrics: dict[str, float] = {}
    num_updates = 0
    total_env_steps = 0

    print(f"Pornire antrenare {alg} pe 1 tren ({num_episodes} episoade, rollout = {cfg.rollout_steps})")

    for ep in range(1, num_episodes + 1):
        obs, info = env.reset(regenerate_rail = True, regenerate_schedule = True)
        prev_deadlocked = set()
        ep_reward = 0.0
        ep_steps = 0

        while True:
            handles = range(env.get_num_agents())
            was_done = {h: env.agents[h].state == TrainState.DONE for h in handles}
            actions = {}

            for h in handles:
                if info["action_required"].get(h, False) and not was_done[h]:
                    obs_vec = normalize_obs(obs[h])
                    mask = filter_mask_for_moving(valid_actions(env, h))
                    action, log_prob = agent.act(obs_vec, mask, deterministic = False)
                    agent.buffer.start_transition(h, obs_vec, mask, action, log_prob)
                    actions[h] = action
                else:
                    actions[h] = 0

            next_obs, raw_rewards, dones, next_info = env.step(actions)
            ep_steps += 1
            total_env_steps += 1
            current_deadlocked = get_deadlocked_trains(env)
            all_done = bool(dones.get("__all__", False))

            for h in handles:
                shaped_r = shape_reward(env, h, raw_rewards[h], next_info, deadlocked_trains = current_deadlocked, was_done = was_done[h], prev_deadlocked = prev_deadlocked)
                ep_reward += shaped_r
                agent.buffer.add_reward(h, shaped_r)

                done_h = bool(dones.get(h, False) or all_done)
                need_next_action = bool(next_info["action_required"].get(h, False))
                if agent.buffer.has_pending(h) and (done_h or need_next_action):
                    agent.buffer.finish_transition(h, normalize_obs(next_obs.get(h)), done = done_h)

            # facem update la a2c cand s au strans suficiente decizii
            if len(agent.buffer) >= cfg.rollout_steps:
                last_metrics = agent.update()
                num_updates += 1

            obs, info = next_obs, next_info
            prev_deadlocked = current_deadlocked

            if all_done:
                agent.buffer.pending.clear()
                break

        arrived = env.agents[0].state == TrainState.DONE
        recent_arrivals.append(int(arrived))
        recent_rewards.append(ep_reward)
        recent_steps.append(ep_steps)

        if ep % log_every == 0:
            arr_rate = 100.0 * float(np.mean(recent_arrivals[-log_every:]))
            avg_r = float(np.mean(recent_rewards[-log_every:]))
            avg_s = float(np.mean(recent_steps[-log_every:]))
            c_loss = last_metrics.get("critic_loss", float("nan"))
            ent = last_metrics.get("entropy", float("nan"))
            extra = f"| clip = {last_metrics.get('clip_frac', 0.0):.2f}" if use_ppo else ""
            print(f"Episod {ep:3d}/{num_episodes} | pasi = {total_env_steps:5d} | updates = {num_updates:2d} | "
                  f"sosiri = {arr_rate:5.1f}% | R = {avg_r:6.2f} | L = {avg_s:5.1f} | "
                  f"critic_loss = {c_loss:6.2f} | entropy = {ent:.3f}{extra}")

    agent.save(save_dir)
    print(f"Model salvat in {save_dir}")

    # evaluare finala deterministica
    eval_rate, eval_reward, eval_steps = evaluate_agent(agent, env, num_episodes = 50)
    print(
        f"Evaluare determinista (50 ep): sosiri = {100.0 * eval_rate:.1f}% | "
        f"R_mediu = {eval_reward:.2f} | pasi_medii = {eval_steps:.1f}"
    )

if __name__ == "__main__":
    train_one_train(use_ppo = True)