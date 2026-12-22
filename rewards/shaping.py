from copy import deepcopy
from flatland.envs.step_utils.states import TrainState
from eval.evaluate import get_deadlocked_trains as _eval_get_deadlocked_trains

# coeficienti centralizati ca sa poata fi opriti/modificato usor la ablation
DEFAULT_REWARD_CONFIG = {
    "use_shaping": True,
    "arrival_bonus": 10.0,  #bonus pt cand trenul ajunge la destinatie
    "deadlock_penalty": -5.0,   # penalizare pt cand trenul intra in deadlock
    "step_penalty": -0.01   # penalizare pt fiecare pas facut
}

def get_reward_config(use_shaping: bool = True, **overrides) -> dict:
    # retunrneaza o copie a config ului de recompensa cu modificarile cerute
    cfg = deepcopy(DEFAULT_REWARD_CONFIG)
    cfg["use_shaping"] = use_shaping
    cfg.update(overrides)
    return cfg

def get_deadlocked_trains(env) -> set:
    # reutilizez detectia de deadlock din eval/evaluate.py
    return _eval_get_deadlocked_trains(env)

def shape_reward(env, handle: int, reward: float, info: dict, config: dict | None = None, deadlocked_trains: set | None = None, was_done: bool = False, prev_deadlocked: set | None = None) -> float:
    # calculez recompensa modificata pt trenul handle
    # parametri optionali: -config = dict cu cheile din DEFAULT_REWARD_CONFIG
    #                      -deadlocked_trains = multimea deadlock urilor deja calculata pe pasul curent (evita recalcularea)
    #                      -was_done = True daca trenul era deja DONE inainte de pas (evita dublu reward)
    #                      -prev_deadlocked = multimea deadlock urilor de la pasul anterior(penalizeaza doar la intrarea in deadlock)
    cfg = DEFAULT_REWARD_CONFIG if config is None else config
    base_reward = float(reward)

    if not cfg.get("use_shaping", True):
        return base_reward

    if was_done:
        return base_reward

    shaped = base_reward
    agent = env.agents[handle]

    # 1. bonus la sosire
    if agent.state == TrainState.DONE:
        return shaped + float(cfg.get("arrival_bonus", 0.0))

    # 2. penalizare per pas cat timp trenul nu a ajuns la destinatie
    shaped += float(cfg.get("step_penalty", 0.0))

    # 3. penalizare pt deadlock
    if deadlocked_trains is None:
        deadlocked_trains = get_deadlocked_trains(env)
    is_deadlocked = handle in deadlocked_trains
    was_deadlocked = prev_deadlocked is not None and handle in prev_deadlocked
    if is_deadlocked and not was_deadlocked:
        shaped += float(cfg.get("deadlock_penalty", 0.0))

    return float(shaped)