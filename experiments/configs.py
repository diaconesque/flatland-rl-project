from envs.make_env import LEVELS
from rewards.shaping import get_reward_config

# parametrii care sunt la fel pentru toti agentii DQN
BASE_CONFIG = {
    "gamma": 0.99,
    "lr": 3e-4,
    "batch_size": 128,
    "memory_size": 100_000,
    "hidden": 128,
    "target_update": 1000,      # la cati pasi de antrenare se copiaza target network
    "eps_start": 1.0,
    "eps_end": 0.01,
    "per_alpha": 0.6,
    "per_beta_start": 0.4,
    "per_beta_end": 1.0,
}

# ce difera de la un agent la altul
# la ablation scoatem cate o singura componenta din dqn_imbunatatit
VARIANTS = {
    "dqn_clasic":      {"double": False, "dueling": False, "per": False, "n_step": 1, "use_shaping": True},
    "dqn_imbunatatit": {"double": True, "dueling": True, "per": True, "n_step": 3, "use_shaping": True},
    "fara_per":        {"double": True, "dueling": True, "per": False, "n_step": 3, "use_shaping": True},
    "fara_nstep":      {"double": True, "dueling": True, "per": True, "n_step": 1, "use_shaping": True},
    "fara_shaping":    {"double": True, "dueling": True, "per": True, "n_step": 3, "use_shaping": False},
}

ABLATION_VARIANTS = ["dqn_imbunatatit", "fara_per", "fara_nstep", "fara_shaping"]

# LEVELS nu are un nivel cu 1 tren (nivelul 1 are 3), asa ca prima etapa
# foloseste harta nivelului 1 cu un singur tren
ONE_TRAIN = LEVELS[1].copy()
ONE_TRAIN["trains"] = 1

# min_arrival = cate trenuri (%) trebuie sa ajunga ca sa trecem la etapa urmatoare
PLAN = [
    {"name": "1_tren", "env": ONE_TRAIN, "total_steps": 100_000, "min_arrival": 80},
    {"name": "3_trenuri", "env": LEVELS[1], "total_steps": 150_000, "min_arrival": 0},
    {"name": "5_trenuri", "env": LEVELS[2], "total_steps": 200_000, "min_arrival": 0},
]

# Seed-uri: cele de test sunt 10000..10199 (eval/evaluate.py), deci nu le atingem aici
VALIDATION_SEEDS = list(range(500_000, 500_030))


def train_env_seed(run_seed, episode):
    # alta harta la fiecare episod; fiecare rulare are intervalul ei
    return 1_000_000 * (run_seed + 1) + episode


def make_config(variant, env_config, total_steps, seed, level=None):
    config = BASE_CONFIG.copy()
    config.update(VARIANTS[variant])
    config["variant"] = variant
    config["level"] = level
    config["seed"] = seed
    config["total_steps"] = total_steps     # nr de pasi de simulare
    config["env"] = env_config
    config["reward"] = get_reward_config(use_shaping=config["use_shaping"])
    return config
