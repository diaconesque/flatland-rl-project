from dataclasses import dataclass
import numpy as np
import tensorflow as tf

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

if __name__ == "__main__":
    cfg = A2CPPOConfig()
    keras.utils.set_random_seed(cfg.seed)

    actor, critic = build_actor_critic(cfg)

    # observatie fictiva 
    rng = np.random.default_rng(cfg.seed)
    obs_example = rng.uniform(-1.0, 1.0, size = (cfg.obs_dim,)).astype(np.float32)
    mask_example = np.array([True, False, True, False, True], dtype = bool)

    fake_logits = tf.constant([[0.2, 100.0, 1.5, 50.0, -0.3]], dtype = tf.float32)
    masked_l, log_p, probs = get_action_distribution(fake_logits, mask_example[np.newaxis, :])
    print("Logit uri brute: ", fake_logits.numpy()[0])
    print("Logit uri mascate: ", masked_l.numpy()[0])
    print("Probabilitati: ", np.round(probs.numpy()[0], 4))
    assert probs.numpy()[0, 1] == 0.0 and probs.numpy()[0, 3] == 0.0
    assert np.isclose(probs.numpy()[0].sum(), 1.0)
    assert int(tf.argmax(masked_l[0], axis = -1).numpy()) == 2

    det_action, det_log_prob = select_action(actor, obs_example, mask_example, deterministic = True)
    print(f"\nEvaluare: actiunea {det_action} | log_prob = {det_log_prob:.4f}")
    assert mask_example[det_action]

    counts = np.zeros(cfg.num_actions, dtype = int)
    for _ in range(200):
        act, lp = select_action(actor, obs_example, mask_example, deterministic = False)
        assert mask_example[act], f"A ales o actiune invalida: {act}!"
        assert np.isfinite(lp), f"log_prob invalid: {lp}"
        counts[act] += 1

    print(f"Antrenare: {counts}")
    print("[OK] Action masking si selectia de actiuni functioneaza corect")