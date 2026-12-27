import sys
from pathlib import Path
import numpy as np

# adaug radacina proiectului ca sa mearga importurile 
sys.path.append(str(Path(__file__).resolve().parent.parent))

from envs.make_env import create_flatland_env
from obs.observation import normalize_obs, sees_other_train, valid_actions

def run_tests():
    # 1. caz limita: observatie lipsa
    empty_vec = normalize_obs(None)
    assert empty_vec.shape == (252,), f"Shape gresit pentru None: {empty_vec.shape}"
    assert np.all(np.isfinite(empty_vec)), f"Contine NaN/inf pentru None"

    # 2. mediu flatland real: nivel cu 3 trenuri, 20 pasi
    env = create_flatland_env(width = 25, height = 25, trains = 3, stops = 3, malfunction_rate = 0.0, seed = 42)
    obs, info = env.reset(regenerate_rail = True, regenerate_schedule = True)

    for step in range(20):
        actions = {}
        for handle in range(env.get_num_agents()):
            vec = normalize_obs(obs[handle])
            mask = valid_actions(env, handle)

            assert vec.shape == (252,), f"La pasul {step}, tren {handle}: shape {vec.shape} != (252,)"
            assert vec.dtype == np.float32, f"Dtype gresit: {vec.dtype}"
            assert np.all(np.isfinite(vec)), f"Valori infinite la pasul {step}, tren {handle}"
            assert np.all((vec >= -1.0) & (vec <= 1.0)), (f"Valori in afara [-1; 1]: min = {vec.min()}, max = {vec.max()}")
            assert mask.shape == (5,) and mask.dtype == bool, f"Masca invalida: {mask}"
            assert mask.any(), f"Masca complet False la pasul {step}, tren {handle}"

            # aleg o actiune valida la intamplare pt test
            valid_idx = np.flatnonzero(mask)
            actions[handle] = int(np.random.choice(valid_idx))

        obs, rewards, dones, info = env.step(actions)
        if dones["__all__"]:
            break

    print("[OK] Toate testele pt normalizare_obs si valid actions au trecut")
    print(f"Ex vector: shape = {vec.shape}, min = {vec.min():.3f}, max = {vec.max():.3f}")
    print(f"Ex masca tren 0: {valid_actions(env, 0)}")

def test_waiting():
    # trenul are voie sa astepte doar daca vede alt tren in fata
    # cu 1 tren nu asteapta niciodata, cu 5 trenuri trebuie sa apara ambele situatii
    rng = np.random.default_rng(0)
    for trains, expected in ((1, {False}), (5, {False, True})):
        seen = set()
        for seed in range(3):
            env = create_flatland_env(trains = trains, malfunction_rate = 0.0, seed = seed)
            obs, info = env.reset(regenerate_rail = True, regenerate_schedule = True)
            done = False
            while not done:
                actions = {}
                for handle in range(trains):
                    mask = valid_actions(env, handle)
                    assert mask.any()
                    if info["action_required"][handle] and mask[1:4].any():
                        can_wait = sees_other_train(env, handle)
                        assert mask[0] == mask[4] == can_wait
                        seen.add(can_wait)
                    actions[handle] = int(rng.choice(np.flatnonzero(mask)))
                obs, rewards, dones, info = env.step(actions)
                done = dones["__all__"]
        assert seen == expected, f"{trains} trenuri: {seen}"
    print("[OK] Regula de asteptare")

if __name__ == "__main__":
    run_tests()
    test_waiting()