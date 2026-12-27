from dataclasses import dataclass
import numpy as np
import tensorflow as tf
import sys
from pathlib import Path

keras = tf.keras
layers = keras.layers

MASK_VALUE = -1e9   # valoare foarte negativa pusa peste logit urile actiunilor invalide

@dataclass
class A2CPPOConfig:
    # interfata cu mediul flatland
    obs_dim: int = 252  # dim vectorului din normalize_obs
    num_actions: int = 5    # nr de actiuni posibile

    # arhitectura retelelor neurale
    hidden_sizes: tuple[int, ...] = (128, 128)  # 2 straturi ascunse a cate 128 neuroni

    # hiperparametri de invatare
    learning_rate: float = 3e-4     # 0.0003
    gamma: float = 0.99     # factor de discount (importanta viitorului)
    gae_lambda: float = 0.95    # cat de lunga e memoria recompensei
    value_coef: float = 0.5     # cat cantareste eroarea criticului in loss ul total
    entropy_coef: float = 0.01      # bonus de explorare
    max_grad_norm: float = 0.5      # frana de siguranta pt gradienti

    # colectarea datelor
    rollout_steps: int = 256     # cate decizii adun inainte de update
    normalize_advantages: bool = True   # pt a stabiliza invatarea

    # comutator si parametri pt ppo
    use_ppo: bool = False   # false pt a2c, true pt ppo
    clip_eps: float = 0.2       # limita max de schimbare a politicii la ppo
    ppo_epochs: int = 4     
    minibatch_size: int = 64

    seed: int = 42     

def build_mlp_network(obs_dim: int, output_dim: int, hidden_sizes: tuple[int, ...], output_gain: float, name: str) -> keras.Model:
    inputs = keras.Input(shape = (obs_dim,), name = f"{name}_input")
    x = inputs

    # straturile ascunse
    for i, units in enumerate(hidden_sizes):
        x = layers.Dense(units, activation = "tanh", kernel_initializer = keras.initializers.Orthogonal(gain = float(np.sqrt(2))), name = f"{name}_dense_{i+1}")(x)

    # stratul de iesire
    outputs = layers.Dense(output_dim, activation = None, kernel_initializer = keras.initializers.Orthogonal(gain = output_gain), name = f"{name}_output")(x)

    return keras.Model(inputs = inputs, outputs = outputs, name = name)

def build_actor_critic(cfg: A2CPPOConfig) -> tuple[keras.Model, keras.Model]:
    actor = build_mlp_network(obs_dim = cfg.obs_dim, output_dim = cfg.num_actions, hidden_sizes = cfg.hidden_sizes, output_gain = 0.01, name = "actor")
    critic = build_mlp_network(obs_dim = cfg.obs_dim, output_dim = 1, hidden_sizes = cfg.hidden_sizes, output_gain = 1.0, name = "critic")
    return actor, critic

def apply_action_mask(logits: tf.Tensor, action_mask) -> tf.Tensor:
    # aplic masca direct pe logit uri, inainte de softmax
    mask_bool = tf.cast(action_mask, dtype = tf.bool)
    mask_fill = tf.constant(MASK_VALUE, dtype = logits.dtype)
    return tf.where(mask_bool, logits, mask_fill)

def get_action_distribution(logits: tf.Tensor, action_mask) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
    # transform logit urile brute si masca in distributie de probabilitati
    masked_logits = apply_action_mask(logits, action_mask)
    log_probs = tf.nn.log_softmax(masked_logits, axis = -1)
    probs = tf.exp(log_probs)
    return masked_logits, log_probs, probs

def select_action(actor: keras.Model, obs_vec: np.ndarray, action_mask: np.ndarray, deterministic: bool = False) -> tuple[int, float]:
    # deterministic = false -> antrenare (pt explorare)
    # deterministic = true -> evaluare
    mask_arr = np.asarray(action_mask, dtype = bool)
    if not np.any(mask_arr):
        raise ValueError("action_mask nu contine actiuni valide")

    # adaug dimensiune de batch: (252,) -> (1, 252)
    obs_batch = np.asarray(obs_vec, dtype = np.float32)[np.newaxis, :]
    logits = actor(obs_batch, training = False)

    if mask_arr.shape != (logits.shape[-1],):
        raise ValueError(f"Masca trebuie sa aiba forma ({logits.shape[-1]},), primit {mask_arr.shape}")

    mask_batch = mask_arr[np.newaxis, :]
    masked_logits, log_probs, _ =get_action_distribution(logits, mask_batch)

    if deterministic:
        action = int(tf.argmax(masked_logits[0], axis = -1).numpy())
    else:
        sampled = tf.random.categorical(masked_logits, num_samples = 1)
        action = int(sampled[0, 0].numpy())

    log_prob = float(log_probs[0, action].numpy())
    return action, log_prob

@dataclass
class Transition:
    # o singura decizie completa a unui tren: de la action_required pana la urmatoarea decizie sau pana la final
    obs: np.ndarray     # starea st, shape (252,), float32
    action_mask: np.ndarray     # masca actiunilor valide la st, shape (5,), bool
    action: int     
    log_prob: float     
    reward: float       # suma recompenselor acumulate intre decizii
    next_obs: np.ndarray        # starea st+1, shape (252,), float32
    done: bool      # True daca trenul a ajuns la destinatie sau s a incheiat episodul

class RolloutBuffer:
    # buffer care retine tranzitiile doar la action required: - pending -> decizii deschise (inca se acumuleaza recompense)
    #                                                         - trajectories -> tarnzitii inchise (in ordine cronologica dupa tren)
    def __init__(self) -> None:
        self.pending: dict[int, dict] = {}
        self.trajectories: dict[int, list[Transition]] ={}
        self._size: int = 0

    def __len__(self) -> None:
        # nr de tranzitii inchise din buffer
        return self._size

    def has_pending(self, handle: int) -> bool:
        # verifica daca trenul handle are deja o decizie deschisa
        return handle in self.pending

    def start_transition(self, handle: int, obs: np.ndarray, action_mask: np.ndarray, action: int, log_prob: float) -> None:
        # deschid o tranzitie noua actunci cand trenul are action_required = True
        if handle in self.pending:
            raise ValueError(f"Trenul {handle} are deja o tranzitie deschisa")

        self.pending[handle] = {
            "obs": np.asarray(obs, dtype = np.float32),
            "action_mask": np.asarray(action_mask, dtype = bool),
            "action": int(action),
            "log_prob": float(log_prob),
            "reward": 0.0
        }

    def add_reward(self, handle: int, reward: float) -> None:
        # adun recompensa primita la pasul curent pt decizia deschisa
        if handle in self.pending:
            self.pending[handle]["reward"] += float(reward)

    def finish_transition(self, handle: int, next_obs: np.ndarray, done: bool) -> None:
        if handle not in self.pending:
            return

        data = self.pending.pop(handle)
        tr = Transition(
            obs = data["obs"],
            action_mask = data["action_mask"],
            action = data["action"],
            log_prob = data["log_prob"],
            reward = data["reward"],
            next_obs = np.asarray(next_obs, dtype = np.float32),
            done = bool(done)
        )

        self.trajectories.setdefault(handle, []).append(tr)
        self._size += 1

    def clear(self, clear_pending: bool = True) -> None:
        # golesc buffer ul dupa update
        self.trajectories.clear()
        self._size = 0
        if clear_pending:
            self.pending.clear()

def compute_gae(rewards: np.ndarray, values: np.ndarray, next_values: np.ndarray, dones: np.ndarray, gamma: float, gae_lambda: float) -> tuple[np.ndarray, np.ndarray]:
    # calculez generalized advantage estimation (gae) pt traiectoria unui tren
    num_steps = len(rewards)
    advantages = np.zeros(num_steps, dtype = np.float32)
    gae = 0.0

    for t in reversed(range(num_steps)):
        not_done = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_values[t] * not_done - values[t]
        gae = delta + gamma * gae_lambda * not_done * gae 
        advantages[t] = gae

    returns = advantages + values
    return advantages.astype(np.float32), returns.astype(np.float32)

def prepare_rollout_batch(buffer: RolloutBuffer, critic: keras.Model, cfg: A2CPPOConfig) -> dict[str, np.ndarray]:
    # transform bufferul intr un singur batch plat pt antrenare
    if len(buffer) == 0:
        raise ValueError("RolloutBuffer ul este gol")

    all_obs, all_masks, all_actions = [], [], []
    all_old_log_probs, all_advantages, all_returns = [], [], []

    for tr in buffer.trajectories.values():
        if not tr:
            continue
        obs_h = np.stack([t.obs for t in tr], axis = 0).astype(np.float32)
        next_obs_h = np.stack([t.next_obs for t in tr], axis = 0).astype(np.float32)
        masks_h = np.stack([t.action_mask for t in tr], axis = 0).astype(bool)
        actions_h = np.array([t.action for t in tr], dtype = np.int32)
        old_lp_h = np.array([t.log_prob for t in tr], dtype = np.float32)
        rewards_h = np.array([t.reward for t in tr], dtype = np.float32)
        dones_h = np.array([t.done for t in tr], dtype = np.float32)

        # evaluam V(s) si V(s') o singura data per traiectorie
        values_h = np.squeeze(critic(obs_h, training = False).numpy(), axis = -1)
        next_values_h = np.squeeze(critic(next_obs_h, training = False).numpy(), axis = -1)

        adv_h, ret_h = compute_gae(rewards_h, values_h, next_values_h, dones_h, cfg.gamma, cfg.gae_lambda)

        all_obs.append(obs_h)
        all_masks.append(masks_h)
        all_actions.append(actions_h)
        all_old_log_probs.append(old_lp_h)
        all_advantages.append(adv_h)
        all_returns.append(ret_h)

    advantages = np.concatenate(all_advantages, axis = 0).astype(np.float32)
    if cfg.normalize_advantages and len(advantages) > 1:
        advantages = ((advantages - advantages.mean()) / (advantages.std() + 1e-8)).astype(np.float32)
    
    return {
        "obs": np.concatenate(all_obs, axis = 0),
        "action_masks": np.concatenate(all_masks, axis = 0),
        "actions": np.concatenate(all_actions, axis = 0),
        "old_log_probs": np.concatenate(all_old_log_probs, axis = 0),
        "advantages": advantages,
        "returns": np.concatenate(all_returns, axis = 0).astype(np.float32)
    }

def a2c_update(actor: keras.Model, critic: keras.Model, optimizer: keras.optimizers.Optimizer, batch: dict[str, np.ndarray], cfg: A2CPPOConfig) -> dict[str, float]:
    # executa un singur pas de invatare peste tot batch ul din rollout
    obs = tf.convert_to_tensor(batch["obs"], dtype = tf.float32)
    masks = tf.convert_to_tensor(batch["action_masks"], dtype = tf.bool)
    actions = tf.convert_to_tensor(batch["actions"], dtype = tf.int32)
    advantages = tf.convert_to_tensor(batch["advantages"], dtype = tf.float32)
    returns = tf.convert_to_tensor(batch["returns"], dtype = tf.float32)

    trainable_vars = actor.trainable_variables + critic.trainable_variables

    with tf.GradientTape() as tape:
        logits = actor(obs, training = True)
        _, log_probs, probs = get_action_distribution(logits, masks)

        # extrag log p(at | st) strict pt actiunea aleasa pe fiecare rand
        batch_indices = tf.range(tf.shape(actions)[0], dtype = tf.int32)
        gather_indices = tf.stack([batch_indices, actions], axis = 1)
        chosen_log_probs = tf.gather_nd(log_probs, gather_indices)

        actor_loss = -tf.reduce_mean(chosen_log_probs * advantages)

        values = tf.squeeze(critic(obs, training = True), axis = -1)
        critic_loss = tf.reduce_mean(tf.square(returns - values))

        # pozitiile imvalide se pun explicit pe 0
        safe_log_probs = tf.where(masks, log_probs, tf.zeros_like(log_probs))
        entropy = -tf.reduce_mean(tf.reduce_sum(probs * safe_log_probs, axis = -1))

        total_loss = actor_loss + cfg.value_coef * critic_loss - cfg.entropy_coef * entropy

    grads = tape.gradient(total_loss, trainable_vars)
    grads, grad_norm = tf.clip_by_global_norm(grads, cfg.max_grad_norm)
    optimizer.apply_gradients(zip(grads, trainable_vars))

    return {
        "total_loss": float(total_loss.numpy()),
        "actor_loss": float(actor_loss.numpy()),
        "critic_loss": float(critic_loss.numpy()),
        "entropy": float(entropy.numpy()),
        "grad_norm": float(grad_norm.numpy())
    }

if __name__ == "__main__":
    # adaug radacina proiectului ca sa mearga importurile
    project_root = str(Path(__file__).resolve().parent.parent)
    if project_root not in sys.path:
        sys.path.append(project_root)

    from flatland.envs.step_utils.states import TrainState
    from envs.make_env import create_flatland_env
    from obs.observation import normalize_obs, valid_actions
    from rewards.shaping import get_deadlocked_trains, shape_reward

    # 1. verificare gae pe un exemplu mic
    # t = 1 (done = True):  delta1 = 4.0 + 0 - 3.0 = 1.0  -> A1 = 1.0,  return1 = 4.0
    # t = 0 (done = False): delta0 = 1.0 + 0.9 * 3.0 - 2.0 = 1.7
    #                       gae0   = 1.7 + 0.9 * 0.5 * 1.0 = 2.15 -> A0 = 2.15, return0 = 4.15
    toy_adv, toy_ret = compute_gae(
        rewards = np.array([1.0, 4.0], dtype = np.float32),
        values = np.array([2.0, 3.0], dtype = np.float32),
        next_values = np.array([3.0, 100.0], dtype = np.float32),  # 100.0 trebuie ignorat (done = True)
        dones = np.array([0.0, 1.0], dtype = np.float32),
        gamma = 0.9,
        gae_lambda = 0.5,
    )
    print(f"Test gae manual -> adv: {toy_adv} | ret: {toy_ret}")
    assert np.allclose(toy_adv, [2.15, 1.0]), f"GAE gresit: {toy_adv}"
    assert np.allclose(toy_ret, [4.15, 4.0]), f"Returns gresit: {toy_ret}"

    # 2. rollout real pe 1 tren + pregatire batch + 1 update A2C
    cfg = A2CPPOConfig()
    keras.utils.set_random_seed(cfg.seed)
    actor, critic = build_actor_critic(cfg)
    optimizer = keras.optimizers.Adam(learning_rate = cfg.learning_rate)
    buffer = RolloutBuffer()

    env = create_flatland_env(width = 25, height = 25, trains = 1, stops = 2, malfunction_rate = 0.0, seed = cfg.seed)
    obs, info = env.reset(regenerate_rail = True, regenerate_schedule = True)
    prev_deadlocked = set()

    for _ in range(100):
        handles = range(env.get_num_agents())
        was_done = {h: env.agents[h].state == TrainState.DONE for h in handles}
        actions = {}

        for h in handles:
            if info["action_required"].get(h, False) and not was_done[h]:
                obs_vec = normalize_obs(obs[h])
                mask = valid_actions(env, h)
                action, log_prob = select_action(actor, obs_vec, mask, deterministic = False)
                buffer.start_transition(h, obs_vec, mask, action, log_prob)
                actions[h] = action
            else:
                actions[h] = 0

        next_obs, raw_rewards, dones, next_info = env.step(actions)
        current_deadlocked = get_deadlocked_trains(env)
        all_done = bool(dones.get("__all__", False))

        for h in handles:
            shaped_r = shape_reward(env, h, raw_rewards[h], next_info, deadlocked_trains=current_deadlocked, was_done=was_done[h], prev_deadlocked=prev_deadlocked)
            buffer.add_reward(h, shaped_r)

            done_h = bool(dones.get(h, False) or all_done)
            need_next_action = bool(next_info["action_required"].get(h, False))
            if buffer.has_pending(h) and (done_h or need_next_action):
                buffer.finish_transition(h, normalize_obs(next_obs.get(h)), done = done_h)

        obs, info = next_obs, next_info
        prev_deadlocked = current_deadlocked
        if all_done:
            break

    batch = prepare_rollout_batch(buffer, critic, cfg)
    print(f"Batch pregatit: N = {len(batch['obs'])} decizii")
    print(f"Avantaje normalizate -> mean = {batch['advantages'].mean():.4f} | std = {batch['advantages'].std():.4f}")
    
    assert np.isclose(batch["advantages"].mean(), 0.0, atol = 1e-5)
    assert np.isclose(batch["advantages"].std(), 1.0, atol = 1e-4)

    actor_before = [w.copy() for w in actor.get_weights()]
    critic_before = [w.copy() for w in critic.get_weights()]

    metrics = a2c_update(actor, critic, optimizer, batch, cfg)
    buffer.clear()

    actor_changed = any(not np.allclose(w1, w2) for w1, w2 in zip(actor_before, actor.get_weights()))
    critic_changed = any(not np.allclose(w1, w2) for w1, w2 in zip(critic_before, critic.get_weights()))

    print(f"Metrici update A2C: {metrics}")
    print(f"Actor modificat: {actor_changed} | Critic modificat: {critic_changed}")
    assert all(np.isfinite(v) for v in metrics.values())
    assert metrics["entropy"] >= 0.0
    assert actor_changed and critic_changed
    assert len(buffer) == 0