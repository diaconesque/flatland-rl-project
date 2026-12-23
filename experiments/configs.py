from copy import deepcopy

from envs.make_env import LEVELS
from rewards.shaping import get_reward_config

# ============================================================
# Hiperparametri (din planul proiectului)
# ============================================================

BASE_CONFIG = {
    # DQN clasic
    "gamma": 0.99,
    "lr": 3e-4,
    "batch_size": 128,
    "memory_size": 100_000,
    "hidden": 128,
    "target_update": 1000,      # la cati pasi de antrenare se copiaza target network
    "eps_start": 1.0,
    "eps_end": 0.01,
    # flag-uri pentru DQN imbunatatit
    "double": False,
    "dueling": False,
    "per": False,
    "per_alpha": 0.6,
    "per_beta_start": 0.4,
    "per_beta_end": 1.0,
    "n_step": 1,
    # recompensa
    "use_shaping": True,
}

# fiecare varianta spune doar ce se schimba fata de BASE_CONFIG
IMPROVED = {"double": True, "dueling": True, "per": True, "n_step": 3}

VARIANTS = {
    "dqn_clasic": {},
    "dqn_imbunatatit": {**IMPROVED},
    # ablation: din DQN-ul imbunatatit scoatem cate o singura componenta
    "fara_per": {**IMPROVED, "per": False},
    "fara_nstep": {**IMPROVED, "n_step": 1},
    "fara_shaping": {**IMPROVED, "use_shaping": False},
}

ABLATION_VARIANTS = ["dqn_imbunatatit", "fara_per", "fara_nstep", "fara_shaping"]

# ============================================================
# Etapele de curriculum: 1 tren -> 3 trenuri -> 5 trenuri
# ============================================================
# LEVELS nu are un nivel cu 1 tren (nivelul 1 are 3), asa ca prima etapa
# foloseste harta nivelului 1 cu un singur tren

# min_arrival = pragul (%) sub care curriculum-ul se opreste (punctul de control din plan)
CURRICULUM = [
    {"name": "1_tren", "env": {**LEVELS[1], "trains": 1}, "total_steps": 100_000, "min_arrival": 80.0},
    {"name": "3_trenuri", "env": LEVELS[1], "total_steps": 150_000, "min_arrival": None},
    {"name": "5_trenuri", "env": LEVELS[2], "total_steps": 200_000, "min_arrival": None},
]

# ============================================================
# Seed-uri
# ============================================================
# TEST_SEEDS din eval/evaluate.py sunt 10000..10199, deci nu le atingem aici

VALIDATION_SEEDS = list(range(500_000, 500_030))   # pentru pragul din curriculum


def train_env_seed(run_seed, episode):
    # fiecare rulare are propriul interval de harti de antrenare
    return 1_000_000 * (run_seed + 1) + episode


# ============================================================
# Config-ul complet al unei rulari
# ============================================================

def make_config(variant, env_cfg, total_steps, seed, level=None):
    cfg = deepcopy(BASE_CONFIG)
    cfg.update(VARIANTS[variant])
    cfg["variant"] = variant
    cfg["level"] = level
    cfg["seed"] = seed
    cfg["total_steps"] = total_steps    # bugetul, in pasi de simulare
    cfg["env"] = deepcopy(env_cfg)
    cfg["reward"] = get_reward_config(use_shaping=cfg["use_shaping"])
    return cfg
