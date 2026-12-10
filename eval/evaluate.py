import sys
from pathlib import Path
import numpy as np
from flatland.envs.step_utils.states import TrainState
# adaugam radacina proiectului in sys.path pentru importul din envs
sys.path.append(str(Path(__file__).resolve().parent.parent))
from envs.make_env import create_flatland_env, LEVELS
from baselines.random_agent import random_policy


TEST_SEEDS = {
    1: list(range(10000, 10050)),  # 10000..10049 (50 de seed-uri de test pt fiecare nivel)
    2: list(range(10050, 10100)),  # 10050..10099 
    3: list(range(10100, 10150)),  # 10100..10149 
    4: list(range(10150, 10200)),  # 10150..10199 
}

# evalueaza un agent pe un nivel dat folosind o lista de seed-uri
# si returneaza un dict cu  trenuri ajunse(%), recompensa normalizata, episoade cu deadlock(%)

def evaluate(agent, level, seeds=None):

    if seeds is None:
        seeds = TEST_SEEDS[level]
    
    cfg = LEVELS[level]
    completion_rates = []
    normalized_rewards = []
    deadlock_count = 0

    for seed in seeds:
        # cream mediul cu configuratia nivelului si seed-ul curent
        env = create_flatland_env(
            width=cfg["width"],
            height=cfg["height"],
            trains=cfg["trains"],
            stops=cfg["stops"],
            malfunction_rate=cfg["malfunction_rate"],
            min_duration=cfg["min_duration"],
            max_duration=cfg["max_duration"],
            speed_ratios=cfg["speed_ratios"],
            seed=seed
        )

        trains = env.get_num_agents()
        max_steps = env._max_episode_steps
        obs, info = env.reset(regenerate_rail=True, regenerate_schedule=True)

        total_rewards = {train: 0.0 for train in range(trains)}
        step_count = 0

        while True:
            # suporta atat agenti cu metoda select_action(obs, info) cat si functii (random_policy)
            if hasattr(agent, "select_action"):
                actions = agent.select_action(obs, info)
            else:
                actions = agent(info, trains)

            next_obs, rewards, dones, info = env.step(actions)

            for train in range(trains):
                total_rewards[train] += rewards[train]

            step_count += 1
            obs = next_obs

            if dones["__all__"]:
                break

        # trenuri ajunse la destinatie in episodul curent
        done_trains = sum(1 for a in range(trains) if env.agents[a].state == TrainState.DONE)
        completion_rate = (done_trains / trains) * 100
        completion_rates.append(completion_rate)

        # recompensa normalizata 
        suma_recompense = sum(total_rewards.values())
        norm_reward = 1.0 + (suma_recompense / (max_steps * trains))
        normalized_rewards.append(float(np.clip(norm_reward, 0.0, 1.0)))

        # deadlock: episodul s a oprit inainte de max_steps fara ca toate trenurile sa ajunga
        if done_trains < trains and step_count < max_steps:
            deadlock_count += 1

    nr_ep = len(seeds)
    return {
        "level": level,
        "completion_rate": float(np.mean(completion_rates)),
        "normalized_reward": float(np.mean(normalized_rewards)),
        "deadlock_rate": (deadlock_count / nr_ep) * 100
    }


if __name__ == "__main__":

    seeds_test = [10, 20, 30, 42, 100]

    rezultate1 = evaluate(agent=random_policy, level=1, seeds=seeds_test)
    print(rezultate1)

    rezultate2 = evaluate(agent=random_policy, level=2, seeds=seeds_test)
    print(rezultate2)