import gc
import sys
import tempfile
import weakref
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent))
from agents.dqn import N_ACTIONS, STATE_DIM, DQNAgent, DuelingQNetwork
from agents.replay import MultiStepBuffer, PERBuffer, ReplayBuffer, SumTree
from envs.make_env import LEVELS, create_flatland_env
from experiments.configs import VARIANTS, make_config, train_env_seed
from rewards.shaping import get_reward_config
import train
from train import free_old_maps, get_beta, get_epsilon, load_agent, play_episode


def config(level=1):
    return make_config("dqn_clasic", LEVELS[level], 1000, seed=0, level=level)

# acelasi config, dar cu Double si Dueling pornite
def double_dueling_config():
    cfg = config()
    cfg.update(double=True, dueling=True)
    return cfg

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

# verificam daca SumTree alege proportional cu prioritatea si nu ajunge niciodata la un loc gol
def test_sumtree():
    tree = SumTree(5)
    for i in range(3):
        tree.add(i + 1.0, i)
    draws = [tree.get(s)[2] for s in np.linspace(0, tree.total, 6000)]
    assert np.allclose(np.bincount(draws) / 6000, [1 / 6, 2 / 6, 3 / 6], atol=0.01)
    for i in range(3, 7):       # 5 si 6 suprascriu 0 si 1
        tree.add(i + 1.0, i)
    assert sorted(tree.data) == [2, 3, 4, 5, 6] and np.isclose(tree.total, 3 + 4 + 5 + 6 + 7)

# verificam prioritatile, ponderile si daca raman impreuna campurile unei experiente
def test_per():
    buffer = PERBuffer(8, alpha=0.6, seed=0)
    for i in range(4):
        buffer.store(np.full(STATE_DIM, i), np.full(STATE_DIM, i + 1), i, i, np.arange(5) == i, i == 3)
    errors = np.array([0.1, -1.0, 2.0, 4.0])
    buffer.update_priorities(np.arange(4) + 7, errors)
    p = (np.abs(errors) + 1e-5) ** 0.6
    probs = p / p.sum()
    states, next_states, actions, rewards, next_masks, dones, idxs, weights = buffer.sample(20_000, beta=0.5)
    assert np.allclose(np.bincount(actions) / 20_000, probs, atol=0.01)
    assert np.all(states[:, 0] == actions) and np.all(next_states[:, 0] == actions + 1) and np.all(rewards == actions)
    assert np.all(next_masks.argmax(axis=1) == actions) and np.all((dones == 1) == (actions == 3))
    expected = (4 * probs) ** -0.5
    assert np.allclose(weights, (expected / expected.max())[actions], atol=1e-5)
    # o experienta noua primeste prioritatea maxima
    buffer.store(np.zeros(STATE_DIM), np.zeros(STATE_DIM), 0, 0, np.ones(5, dtype=bool), False)
    assert np.isclose(buffer.tree.tree[4 + 7], p.max())

# verificam daca fiecare loss e inmultit cu ponderea lui
def test_weights():
    agent = DQNAgent(double_dueling_config())
    batch = random_batch(np.random.default_rng(0))
    states, _, actions, rewards, _, _ = batch       # toate sunt finale, deci targetul e chiar recompensa
    errors = rewards - agent.online(states).numpy()[np.arange(128), actions]
    weights = np.random.default_rng(1).random(128).astype(np.float32)
    huber = np.where(np.abs(errors) <= 1, errors ** 2 / 2, np.abs(errors) - 0.5)
    assert np.isclose(agent.learn(batch, weights), np.mean(weights * huber), atol=1e-4)
    assert np.allclose(agent.td_errors, errors, atol=1e-4)

# comparam n-step cu suma calculata direct, cu doua trenuri amestecate, dintre care unul are doar 2 decizii
def test_nstep():
    lengths = {0: 6, 1: 2}
    rewards = {t: np.random.default_rng(t).normal(size=n) for t, n in lengths.items()}
    for n in (1, 3):
        buffer = ReplayBuffer(100, STATE_DIM, N_ACTIONS, seed=0)
        n_step_buffer = MultiStepBuffer(buffer, n, 0.99)
        for i in range(6):
            for t in lengths:
                if i < lengths[t]:      # starea contine trenul si decizia, ca sa o recunoastem
                    n_step_buffer.store(t, np.full(STATE_DIM, 10 * t + i), np.full(STATE_DIM, 10 * t + i + 1), i % 5,
                                        rewards[t][i], np.arange(5) == (i + 1) % 5, i == lengths[t] - 1)
        assert buffer.memory_counter == 8       # nicio decizie pierduta
        seen = set()
        for k in range(8):
            t, i = divmod(int(buffer.state_memory[k, 0]), 10)
            seen.add((t, i))
            end = min(i + n, lengths[t])
            assert np.isclose(buffer.reward_memory[k], sum(0.99 ** j * x for j, x in enumerate(rewards[t][i:end])))
            assert buffer.next_state_memory[k, 0] == 10 * t + end and buffer.action_memory[k] == i % 5
            assert buffer.next_mask_memory[k].argmax() == end % 5
            assert buffer.done_memory[k] == (end == lengths[t])
        assert len(seen) == 8

# verificam daca antrenarea cu PER merge pe un episod real si actualizeaza prioritatile, cu si fara n-step
def test_per_episode():
    for variant in ("fara_nstep", "dqn_imbunatatit"):
        check_per_episode(make_config(variant, LEVELS[1], 1000, seed=0, level=1))

def check_per_episode(cfg):
    buffer = PERBuffer(5000, cfg["per_alpha"], seed=0)
    old_start, train.LEARN_START = train.LEARN_START, 130
    try:
        for episode in range(3):
            env = create_flatland_env(seed=train_env_seed(0, episode), **cfg["env"])
            _, _, losses = play_episode(env, DQNAgent(cfg), buffer, cfg, 0, 1.0)
    finally:
        train.LEARN_START = old_start
    assert losses and np.all(np.isfinite(losses))
    leaves = buffer.tree.tree[4999:]
    assert len(set(leaves[:buffer.memory_counter])) > 10
    assert np.isclose(sum(leaves), buffer.tree.total)

# verificam daca agentul alege doar actiunile permise de masca
def test_mask():
    for cfg in (config(), double_dueling_config()):
        agent = DQNAgent(cfg)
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

# la Double DQN, reteaua online alege actiunea si reteaua target o evalueaza (aici cu n-step, deci gamma^3)
def test_double():
    cfg = double_dueling_config()
    cfg["n_step"] = 3
    agent = DQNAgent(cfg)
    rng = np.random.default_rng(0)
    # retele diferite, altfel Double da acelasi rezultat ca varianta clasica
    agent.online.set_weights([w + rng.normal(0, 0.1, w.shape) for w in agent.online.get_weights()])
    next_states = rng.random((200, STATE_DIM), dtype=np.float32)
    masks = rng.random((200, 5)) < 0.6
    masks[:, 2] = True
    rewards = rng.normal(size=200).astype(np.float32)
    dones = (rng.random(200) < 0.2).astype(np.float32)
    q_online = np.where(masks, agent.online(next_states).numpy(), -np.inf)
    q_target = np.where(masks, agent.target(next_states).numpy(), -np.inf)
    chosen = q_online.argmax(axis=1)
    assert np.any(chosen != q_target.argmax(axis=1))
    expected = rewards + (1 - dones) * 0.99 ** 3 * q_target[np.arange(200), chosen]
    assert np.allclose(agent.compute_targets(rewards, next_states, masks, dones).numpy(), expected, atol=1e-4)

# la Dueling, media lui Q peste actiuni trebuie sa fie V(s)
def test_dueling():
    agent = DQNAgent(double_dueling_config())
    assert isinstance(agent.online, DuelingQNetwork) and isinstance(agent.target, DuelingQNetwork)
    net = agent.online
    x = np.random.default_rng(0).random((4, STATE_DIM), dtype=np.float32)
    V = net.value(net.value_fc(net.fc2(net.fc1(x)))).numpy()[:, 0]
    assert np.allclose(net(x).numpy().mean(axis=1), V, atol=1e-5)

# verificam daca reteaua online invata si daca reteaua target se actualizeaza la pasii corecti
def test_learning():
    for cfg in (config(), double_dueling_config()):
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
    for cfg in (config(), double_dueling_config()):
        agent = DQNAgent(cfg)
        x = np.random.default_rng(0).random((4, STATE_DIM), dtype=np.float32)
        with tempfile.TemporaryDirectory() as folder:
            agent.save(Path(folder) / "model.npz")
            loaded = load_agent(str(Path(folder) / "model.npz"), cfg)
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


# verificam daca beta creste de la 0.4 la 1.0
def test_beta():
    cfg = config()
    assert np.allclose([get_beta(s, cfg) for s in (0, 500, 1000, 1200)], [0.4, 0.7, 1.0, 1.0])


# verificam daca toate variantele din configs.py se construiesc cu setarile lor
def test_variants():
    for variant, flags in VARIANTS.items():
        agent = DQNAgent(make_config(variant, LEVELS[1], 10, 0))
        assert agent.double == flags["double"]
        assert isinstance(agent.online, DuelingQNetwork) == flags["dueling"]
        assert np.isclose(agent.gamma_n, 0.99 ** flags["n_step"])


if __name__ == "__main__":
    tests = {name[5:]: f for name, f in list(globals().items()) if name.startswith("test_")}
    for name in sys.argv[1:] or tests:
        tests[name]()
        print(f"[OK] {name}")
