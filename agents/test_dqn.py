import gc
import sys
import tempfile
import weakref
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent))
from agents.dqn import N_ACTIONS, STATE_DIM, DQNAgent
from agents.replay import ReplayBuffer
from envs.make_env import LEVELS, create_flatland_env
from experiments.configs import make_config, train_env_seed
from rewards.shaping import get_reward_config
from train import free_old_maps, get_epsilon, load_agent, play_episode


def config(level=1):
    return make_config("dqn_clasic", LEVELS[level], 1000, seed=0, level=level)

# batchul de experiente random pt testarea functiilor de invatare
def random_batch(rng, size=128):
    return (rng.random((size, STATE_DIM), dtype=np.float32), rng.random((size, STATE_DIM), dtype=np.float32),
            rng.integers(N_ACTIONS, size=size).astype(np.int32), rng.normal(size=size).astype(np.float32),
            np.ones((size, N_ACTIONS), dtype=bool), np.ones(size, dtype=np.float32))

# verificam daca ReplayBuffer-ul stocheaza corect experientele si le returneaza in batchuri
def test_buffer():
    buffer = ReplayBuffer(4, STATE_DIM, N_ACTIONS, seed=0)
    for i in range(6):      # 0 si 1 trebuie suprascrise
        buffer.store(np.full(STATE_DIM, i), np.full(STATE_DIM, i + 1), i % 5, i, np.ones(5, dtype=bool), i == 5)
    states, next_states, actions, rewards, next_masks, dones = buffer.sample(200)
    assert set(rewards) == {2, 3, 4, 5}
    # campurile aceleiasi experiente raman impreuna
    assert np.all(states[:, 0] == rewards) and np.all(next_states[:, 0] == rewards + 1)
    assert np.all((dones == 1) == (rewards == 5))

# verificam daca agentul alege doar actiunile permise de masca
def test_mask():
    agent = DQNAgent(config())
    rng = np.random.default_rng(0)
    for i in range(200):
        mask = rng.random(5) < 0.4
        mask[rng.integers(5)] = True
        assert mask[agent.act(rng.random(STATE_DIM, dtype=np.float32), mask, eps=i % 2)]

# verificam daca targetul calculat de agent respecta masca si done
def test_targets():
    agent = DQNAgent(config())
    next_states = np.random.default_rng(0).random((3, STATE_DIM), dtype=np.float32)
    q = agent.target(next_states).numpy()
    masks = np.ones((3, 5), dtype=bool)
    masks[1] = False
    masks[1, np.argmin(q[1])] = True    # singura actiune permisa e cea mai slaba
    rewards = np.array([1, 2, 3], dtype=np.float32)
    dones = np.array([0, 0, 1], dtype=np.float32)
    targets = agent.compute_targets(rewards, next_states, masks, dones).numpy()
    expected = [1 + 0.99 * q[0].max(), 2 + 0.99 * q[1].min(), 3]
    assert np.allclose(targets, expected, atol=1e-4)

# verificam daca reteaua online invata si daca reteaua target se actualizeaza la pasii corecti
def test_learning():
    cfg = config()
    cfg["target_update"] = 50
    agent = DQNAgent(cfg)
    batch = random_batch(np.random.default_rng(0))
    before = [w.copy() for w in agent.target.get_weights()]
    first = agent.learn(batch)
    for _ in range(48):
        agent.learn(batch)
    assert all(np.array_equal(a, b) for a, b in zip(before, agent.target.get_weights()))    # inca inghetata
    agent.learn(batch)
    assert all(np.array_equal(a, b) for a, b in zip(agent.online.get_weights(), agent.target.get_weights()))
    for _ in range(250):
        last = agent.learn(batch)
    assert last < first * 0.2, (first, last)

# verificam daca salvarea si incarcarea agentului pastreaza greutatile retelei online si target
def test_save_load():
    agent = DQNAgent(config())
    x = np.random.default_rng(0).random((4, STATE_DIM), dtype=np.float32)
    with tempfile.TemporaryDirectory() as folder:
        agent.save(Path(folder) / "model.npz")
        loaded = load_agent(str(Path(folder) / "model.npz"), config())
    assert np.allclose(agent.online(x), loaded.online(x))
    assert np.allclose(agent.online(x), loaded.target(x))

# verificam daca episodul de testare se comporta corect cu si fara shaping, si daca recompensele salvate in buffer sunt corecte
def test_episode():
    # fara shaping, recompensele salvate trebuie sa dea exact recompensa bruta a episodului
    for level in (1, 2):
        cfg = config(level)
        for shaping in (False, True):
            cfg["reward"] = get_reward_config(use_shaping=shaping)
            for episode in range(3):
                env = create_flatland_env(seed=train_env_seed(0, episode), **cfg["env"])
                buffer = ReplayBuffer(20_000, STATE_DIM, N_ACTIONS, seed=0)
                steps, total, losses = play_episode(env, DQNAgent(cfg), buffer, cfg, 0, 1.0)
                stored = buffer.reward_memory[:buffer.memory_counter].sum()
                finals = int(buffer.done_memory[:buffer.memory_counter].sum())
                assert finals <= env.get_num_agents() and finals > 0
                if not shaping:
                    assert np.isclose(stored, total, atol=1e-2), (level, episode, stored, total)

# verificam daca dupa functia free_old_maps, harta veche dispare din memorie si nu mai exista referinte catre ea
def test_memory():
    cfg = config()
    env = create_flatland_env(seed=train_env_seed(0, 0), **cfg["env"])
    play_episode(env, DQNAgent(cfg), ReplayBuffer(5000, STATE_DIM, N_ACTIONS, seed=0), cfg, 0, 1.0)
    old_env = weakref.ref(env)
    del env
    free_old_maps()
    gc.collect()
    assert old_env() is None

# verificam daca epsilon scade corect de la 1.0 la 0.01 in timpul antrenarii
def test_epsilon():
    cfg = config()
    assert get_epsilon(0, cfg, 1.0) == 1.0
    assert np.isclose(get_epsilon(500, cfg, 1.0), 0.01)
    assert np.isclose(get_epsilon(1000, cfg, 1.0), 0.01)


def test_unfinished_variants():
    for variant in ("dqn_imbunatatit", "fara_per", "fara_nstep", "fara_shaping"):
        try:
            DQNAgent(make_config(variant, LEVELS[1], 10, 0))
        except NotImplementedError:
            continue
        assert False, variant


if __name__ == "__main__":
    tests = {name[5:]: f for name, f in list(globals().items()) if name.startswith("test_")}
    for name in sys.argv[1:] or tests:
        tests[name]()
        print(f"[OK] {name}")
