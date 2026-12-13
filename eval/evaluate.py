import sys
from pathlib import Path
import numpy as np
from flatland.envs.step_utils.states import TrainState
# adaugam radacina proiectului in sys.path pentru importul din envs
sys.path.append(str(Path(__file__).resolve().parent.parent))
from envs.make_env import create_flatland_env, LEVELS
from baselines.random_agent import random_policy
from baselines.shortest_path_agent import ShortestPathAgent
from flatland.core.grid.grid4_utils import get_new_position
import json
import time


TEST_SEEDS = {
    1: list(range(10000, 10050)),  # 10000..10049 (50 de seed-uri de test pt fiecare nivel)
    2: list(range(10050, 10100)),  # 10050..10099 
    3: list(range(10100, 10150)),  # 10100..10149 
    4: list(range(10150, 10200)),  # 10150..10199 
}


#  primeste mediul si returneaza multimea trenurilor blocate in deadlock
def get_deadlocked_trains(env):
    
    occupied = {}# dictionar care mapeaza fiecare celula ocupata (rand, col) cu id-ul trenului aflat pe ea
    next_cells = {}# dictionar care mapeaza id-ul fiecarui tren cu lista celulelor vecine valide in care poate avansa

    # parcurgem toate trenurile(agentii) din mediu cu id-ul lor i
    for i, a in enumerate(env.agents):      
        if a.state == TrainState.DONE or a.current_configuration is None: # daca trenul a ajuns deja la destinatie sau nu este inca pe harta, il sarim
            continue

        # extragem pozitia (rand, col) si directia (0, 1, 2, 3) curenta a trenului 
        pos, direction = a.current_configuration
        if pos is None or direction is None: # daca pozitia sau directia lipsesc, ignoram trenul
            continue

        occupied[pos] = i # marcam in dictionarul occupied ca celula pos este ocupata in prezent de trenul i
        transitions = env.rail.get_transitions((pos, direction)) # luam directiile valide de iesire din celula pos venind cu directia direction
        next_cells[i] = [get_new_position(pos, d) for d in range(4) if transitions[d]]# calculam coordonatele tuturor celulelor vecine in care trenul i poate intra 

    
    blocked = {  # trenuri blocate = toate celulele in care ar putea intra sunt ocupate
        i for i in next_cells
        if next_cells[i] and all(c in occupied for c in next_cells[i])
    }

    #eliminam blocajele false: un tren care sta in coloana dupa un tren ce se poate misca (doar asteapta, nu e in deadlock)
    changed = True
    while changed:
        changed = False
        for i in list(blocked):
            # verificam daca exista macar o celula urmatoare c ocupata de un tren care nu este in blocked
            if any(occupied[c] not in blocked for c in next_cells[i]):
                blocked.discard(i) # daca trenul din fata lui se poate misca, atunci nici trenul i nu e blocat definitiv
                changed = True # marcam modificarea ca sa mai verificam o data vecinii ramasi

    # returnam multimea finala a id-urilor trenurilor in deadlock 
    return blocked


# 0 - nord, 1 - est, 2 - sud, 3 - vest
# evalueaza un agent pe un nivel dat folosind o lista de seed-uri
# si returneaza un dict cu  trenuri ajunse(%), recompensa normalizata, episoade cu deadlock(%), cate trenuri in deadlock(%)
def evaluate(agent, level, seeds=None):

    if seeds is None:
        seeds = TEST_SEEDS[level]
    
    cfg = LEVELS[level]
    completion_rates = []
    normalized_rewards = []
    deadlock_count = 0
    deadlocked_trains_rates = []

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

        obs, info = env.reset(regenerate_rail=True, regenerate_schedule=True)  # resetam mediul: retea de sine noua & orar nou conform seed-ului
        trains = env.get_num_agents()
        max_steps = env._max_episode_steps # nr max de pasi permisi de mediu inainte ca episodul sa expire

        # pentru  ageentul shortest path
        if hasattr(agent, "env"):
            agent.env = env

        total_rewards = {train: 0.0 for train in range(trains)}
        step_count = 0 # nr de pasi efectuati in episod

        while True:
            # suporta atat agenti cu metoda select_action(obs, info) cat si functii (random_policy)
            if hasattr(agent, "select_action"):
                actions = agent.select_action(obs, info) # cerem agentului sa aleaga actiunile pt toate trenurile pe baza obs curente
            else:
                actions = agent(info, trains) # pt random

            next_obs, rewards, dones, info = env.step(actions) # executam actiunile alese si primim noile informatii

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

        # verificam daca la finalul episodului pentru seed-ul curent au ramas trenuri deadlock
        deadlocked_trains = get_deadlocked_trains(env)
        if len(deadlocked_trains) > 0:
            deadlock_count += 1

        # cat % din totalul trenurilor au ramas in deadlock in medie
        deadlocked_trains_rates.append((len(deadlocked_trains) / trains) * 100)

    nr_ep = len(seeds)
    return {
        "level": level,
        "completion_rate": float(np.mean(completion_rates)),
        "normalized_reward": float(np.mean(normalized_rewards)),
        "deadlock_rate": (deadlock_count / nr_ep) * 100,
        "deadlocked_trains_rate": float(np.mean(deadlocked_trains_rates))
    }


if __name__ == "__main__":

    #rezultate1 = evaluate(agent=random_policy, level=1, seeds=TEST_SEEDS[1])
    #print(rezultate1)

    all_results = []
    agent_sp = ShortestPathAgent(env=None)

    agents_to_eval = [("Random Policy", random_policy),  ("Shortest Path", agent_sp)]

    for level in sorted(LEVELS.keys()):
        print(f"\n=== Evaluare Nivel {level} (50 seed-uri) ===")
        for agent_name, agent_obj in agents_to_eval:
            start_time = time.time()
            res = evaluate(agent=agent_obj, level=level, seeds=TEST_SEEDS[level])
            elapsed = time.time() - start_time

            res["agent"] = agent_name
            res["eval_time_sec"] = round(elapsed, 2)
            all_results.append(res)

            print(
                f"[{agent_name:13s}] "
                f"Completion: {res['completion_rate']:6.2f}% | "
                f"Reward: {res['normalized_reward']:.3f} | "
                f"Deadlock Rate: {res['deadlock_rate']:5.1f}% | "
                f"Deadlocked Trains: {res['deadlocked_trains_rate']:5.2f}% "
                f"({elapsed:.1f}s)"
            )

    json_path = Path(__file__).resolve().parent.parent / "results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=4)

    print(f"\nRezultatele au fost scrise in {json_path}")