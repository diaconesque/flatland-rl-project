# antrenarea unui agent de dqn
import numpy as np
from flatland.envs.rail_env import RailEnv
from flatland.envs.rail_grid_transition_map import RailGridTransitionMap
from flatland.envs.step_utils.states import TrainState
from tensorflow import keras

from agents.dqn import N_ACTIONS, STATE_DIM, DQNAgent
from agents.replay import MultiStepBuffer, PERBuffer, ReplayBuffer
from envs.make_env import create_flatland_env
from experiments.common import episode_results
from experiments.configs import train_env_seed
from obs.observation import normalize_obs, valid_actions
from rewards.shaping import get_deadlocked_trains, shape_reward

LEARN_START = 1000      # incepem sa invatam dupa atatea experiente
LEARN_EVERY = 1         # un pas de invatare la fiecare pas de simulare
EPS_FRACTION = 0.5      # epsilon scade liniar in prima jumatate a bugetului
EPS_START_CONTINUE = 0.3    # cand pornim de la un model deja antrenat, exploram mai putin


# Flatland tine hartile vechi in cache-uri, deci dupa cateva sute de episoade se termina memoria
# Cache-urile doar evita calcule repetate, deci le putem goli fara sa schimbam rezultatele    
def free_old_maps():
   for cls in RailEnv.__mro__ + RailGridTransitionMap.__mro__:
        for function in vars(cls).values():
            if hasattr(function, "cache_clear"):
                function.cache_clear()

# functia de calcul a valorii epsilon, care scade liniar pe masura ce agentul joaca mai multe episoade, pana la valoarea minima eps_end
def get_epsilon(env_steps, cfg, eps_start):
    progress = min(1.0, env_steps / (EPS_FRACTION * cfg["total_steps"]))
    return eps_start + progress * (cfg["eps_end"] - eps_start)

# beta de la PER creste liniar de la per_beta_start la per_beta_end, pe tot bugetul de pasi
def get_beta(env_steps, cfg):
    progress = min(1.0, env_steps / cfg["total_steps"])
    return cfg["per_beta_start"] + progress * (cfg["per_beta_end"] - cfg["per_beta_start"])

# functia care joaca un episod, salveaza experientele si invata pe parcurs
def play_episode(env, agent, buffer, cfg, env_steps, eps_start):
    obs, info = env.reset(regenerate_rail=True, regenerate_schedule=True)
    trains = range(env.get_num_agents())
    open_exp = {}       # un tren este reprezentat prin [stare, actiune, recompensa adunata pana acum]
    n_step_buffer = MultiStepBuffer(buffer, cfg["n_step"], cfg["gamma"])     # nou la fiecare episod
    deadlocked = set()
    total_reward = 0.0
    losses = []
    over = False

    while not over:
        # 1. fiecare tren care are de luat o decizie isi alege actiunea, iar experienta anterioara se salveaza in buffer
        eps = get_epsilon(env_steps, cfg, eps_start)
        actions = {}
        for t in trains:
            actions[t] = 0
            if info["action_required"][t]:
                state = normalize_obs(obs[t])
                mask = valid_actions(env, t)
                if t in open_exp:
                    old_state, old_action, reward_sum = open_exp[t]
                    # salvam in multistep buffer experienta anterioara, cu recompensa adunata pana acum si done=False
                    n_step_buffer.store(t, old_state, state, old_action, reward_sum, mask, False) 
                actions[t] = agent.act(state, mask, eps)
                open_exp[t] = [state, actions[t], 0.0]

        # 2. pasul de simulare, in care mediul executa actiunile alese de agenti, returneaza noile observatii si recompensele
        was_done = [env.agents[t].state == TrainState.DONE for t in trains]
        prev_deadlocked = deadlocked
        obs, rewards, dones, info = env.step(actions)
        deadlocked = get_deadlocked_trains(env)
        over = dones["__all__"]
        env_steps += 1
        total_reward += sum(rewards.values())

        # 3. adunam recompensele pentru fiecare tren care a luat o decizie
        # iar daca un tren a ajuns la destinatie sau a intrat in deadlock, salvam experienta finala in buffer
        for t in trains:
            if t not in open_exp:
                continue
            open_exp[t][2] += shape_reward(env, t, rewards[t], info, cfg["reward"], deadlocked,
                                           was_done[t], prev_deadlocked)
            if over or env.agents[t].state == TrainState.DONE:
                # daca trenul a ajuns la destinatie sau a intrat in deadlock, salvam experienta finala in buffer
                old_state, old_action, reward_sum = open_exp.pop(t)
                n_step_buffer.store(t, old_state, np.zeros(STATE_DIM), old_action, reward_sum,
                                    np.ones(N_ACTIONS, dtype=bool), True)

        # 4. invatam dintr-un lot ales la intamplare
        # daca folosim PER, calculam si ponderile pentru fiecare experienta (cat de relevanta este pt invatare)
        if buffer.memory_counter >= LEARN_START and env_steps % LEARN_EVERY == 0:
            if cfg["per"]:
                *batch, idxs, weights = buffer.sample(cfg["batch_size"], get_beta(env_steps, cfg))
                losses.append(agent.learn(batch, weights))
                buffer.update_priorities(idxs, agent.td_errors)
            else:
                losses.append(agent.learn(buffer.sample(cfg["batch_size"])))

    return env_steps, total_reward, losses

# functia principala de antrenare a agentului DQN, care creeaza mediul, agentul si bufferul de experiente
def train(cfg, logger, init_model=None):
    keras.utils.set_random_seed(cfg["seed"])
    agent = DQNAgent(cfg)
    eps_start = cfg["eps_start"]
    if init_model is not None:
        agent.load(init_model)
        eps_start = EPS_START_CONTINUE
    if cfg["per"]:
        buffer = PERBuffer(cfg["memory_size"], cfg["per_alpha"], cfg["seed"])
    else:
        buffer = ReplayBuffer(cfg["memory_size"], STATE_DIM, N_ACTIONS, cfg["seed"])

    env_steps = 0
    episode = 0
    recent = []
    while env_steps < cfg["total_steps"]:
        env = create_flatland_env(seed=train_env_seed(cfg["seed"], episode), **cfg["env"])
        env_steps, total_reward, losses = play_episode(env, agent, buffer, cfg, env_steps, eps_start)

        arrival_rate, deadlock = episode_results(env)
        eps = get_epsilon(env_steps, cfg, eps_start)
        loss = float(np.mean(losses)) if losses else None
        logger.log_episode(episode, env_steps, arrival_rate, total_reward, deadlock, eps, loss)

        free_old_maps()
        episode += 1
        recent.append(arrival_rate)
        if episode % 25 == 0: # afisam progresul la fiecare 25 de episoade
            print(f"ep {episode} | pasi {env_steps} | sosiri (ultimele 25): {np.mean(recent[-25:]):.0f}% | "
                  f"eps {eps:.2f} | loss {loss}", flush=True)

    path = logger.run_dir / "model.npz"
    agent.save(path)
    return path

# functia de incarcare a unui agent DQN antrenat, care creeaza agentul si ii incarca greutatile
def load_agent(path, cfg):
    agent = DQNAgent(cfg)
    agent.load(path)
    return agent
