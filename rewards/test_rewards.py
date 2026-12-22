import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent))

from flatland.envs.step_utils.states import TrainState
from envs.make_env import create_flatland_env
from rewards.shaping import (DEFAULT_REWARD_CONFIG, get_deadlocked_trains, get_reward_config, shape_reward)

def run_tests():
    # 1. shaping oprit - pt ablation -> trebuie sa intoarca reward ul brut
    cfg_off = get_reward_config(use_shaping = False)
    fake_env_active = SimpleNamespace(agents = [SimpleNamespace(state = TrainState.MOVING)])
    raw_r = -1.0
    assert shape_reward(fake_env_active, 0, raw_r, {}, config = cfg_off) == raw_r

    # 2. tren activ fara deadlock -> reward brut + step penalty
    cfg_on = get_reward_config(use_shaping = True)
    r_step = shape_reward(fake_env_active, 0, raw_r, {}, config = cfg_on, deadlocked_trains = set())
    expected_step = raw_r + DEFAULT_REWARD_CONFIG["step_penalty"]
    assert np.isclose(r_step, expected_step), f"Asteptat {expected_step}, primit {r_step}"

    # 3. bonus la sosire + protectie impotriva double reward
    fake_env_done = SimpleNamespace(agents = [SimpleNamespace(state = TrainState.DONE)])
    
    r_done = shape_reward(fake_env_done, 0, 0.0, {}, config = cfg_on, deadlocked_trains = set(), was_done = False)
    assert np.isclose(r_done, DEFAULT_REWARD_CONFIG["arrival_bonus"])
    
    r_done_again = shape_reward(fake_env_done, 0, 0.0, {}, config = cfg_on, deadlocked_trains = set(), was_done = True)
    assert np.isclose(r_done_again, 0.0)

    # 4. penalizare pt deadlock
    r_dl = shape_reward(
        fake_env_active, 0, raw_r, {}, config=cfg_on, deadlocked_trains={0}, prev_deadlocked=set()
    )
    expected_dl = raw_r + DEFAULT_REWARD_CONFIG["step_penalty"] + DEFAULT_REWARD_CONFIG["deadlock_penalty"]
    assert np.isclose(r_dl, expected_dl), f"Asteptat {expected_dl}, primit {r_dl}"

    r_dl_repeat = shape_reward(
        fake_env_active, 0, raw_r, {}, config=cfg_on, deadlocked_trains={0}, prev_deadlocked={0}
    )
    assert np.isclose(r_dl_repeat, expected_step)

    # 5. test integrare pe mediu real
    env = create_flatland_env(width = 25, height = 25, trains = 3, stops = 3, malfunction_rate = 0.0, seed = 42)
    env.reset(regenerate_rail = True, regenerate_schedule = True)
    actions = {i: 2 for i in range(env.get_num_agents())}
    _, rewards, _, info = env.step(actions)

    dl = get_deadlocked_trains(env)
    assert isinstance(dl, set)

    for handle in range(env.get_num_agents()):
        sr = shape_reward(env, handle, rewards[handle], info)
        assert isinstance(sr, float) and np.isfinite(sr)

    print("[OK] Toate testele pentru rewards/shaping.py au trecut.")
    print(f"Deadlock uri detectate la pasul 1: {dl}")
    print(f"Config default: {DEFAULT_REWARD_CONFIG}")  

if __name__ == "__main__":
    run_tests()