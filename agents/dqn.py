import random

import numpy as np
import tensorflow as tf
from tensorflow.keras import Model, layers, losses, optimizers

STATE_DIM = 252         # cat intoarce normalize_obs
N_ACTIONS = 5
MOVES = [1, 2, 3]       # stanga, inainte, dreapta
EXPLORE_MOVE = 0.9      # cat de des o actiune aleatoare este una de miscare

# am scris acest cod in timp ce ascultam un lucru sa-mi dai de la andra

class QNetwork(Model):
    def __init__(self, n_actions, hidden=128):
        super().__init__()
        self.fc1 = layers.Dense(hidden, activation='relu')
        self.fc2 = layers.Dense(hidden, activation='relu')
        self.fc3 = layers.Dense(n_actions)

    def call(self, x):
        x = tf.convert_to_tensor(x, dtype=tf.float32)
        x = tf.nn.relu(self.fc1(x))
        x = tf.nn.relu(self.fc2(x))
        return self.fc3(x)

    # functia q_values e folosita in act() pentru a obtine Q(s,a) pentru toate actiunile, ca sa alegem cea mai buna
    @tf.function
    def q_values(self, states):
       return self(states)
    
# Epsilon-greedy action
    def act(self, state, mask, epsilon):
        # diferenta fata de laborator: alegem doar dintre actiunile permise de vectorul de masti
        if random.random() < epsilon:
            # daca exploram uniform, trenul sta prea des pe loc, nu ajunge la timp si invata sa stea
            moves = [a for a in MOVES if mask[a]]
            if moves and random.random() < EXPLORE_MOVE:
                return random.choice(moves)
            return random.choice([a for a in range(N_ACTIONS) if mask[a]])
        state = state[np.newaxis, :].astype(np.float32)
        Q = self.q_values(state)[0].numpy()
        Q[~mask] = -np.inf # exclude actiunile nepermise, astfel incat argmax sa nu le aleaga
        return int(np.argmax(Q))

# dueling dqn, in care reteaua se imparte in doua parti
# o parte calculeaza valoarea starii V(s), iar cealalta calculeaza avantajul actiunii A(s,a)
class DuelingQNetwork(Model):
    def __init__(self, n_actions, hidden=128):
        super().__init__()
        self.fc1 = layers.Dense(hidden, activation='relu')
        self.fc2 = layers.Dense(hidden, activation='relu')

        self.value_fc = layers.Dense(hidden, activation='relu')
        self.adv_fc = layers.Dense(hidden, activation='relu')

        self.value = layers.Dense(1)                # V(s)
        self.advantage = layers.Dense(n_actions)    # A(s,a)

    def call(self, x):
        x = tf.convert_to_tensor(x, dtype=tf.float32)
        x = self.fc1(x)
        x = self.fc2(x)

        V = self.value(self.value_fc(x))
        A = self.advantage(self.adv_fc(x))

        A_mean = tf.reduce_mean(A, axis=1, keepdims=True)
        # diferenta fata de laborator: nu limitam Q
        return V + (A - A_mean)

    # actiunea se alege la fel ca la QNetwork
    q_values = QNetwork.q_values
    act = QNetwork.act


# daca nu merge n-step e vina lui arsenal fc
class DQNAgent:
    def __init__(self, cfg):
        # folosim hiperparametrii din config
        self.gamma_n = cfg["gamma"] ** cfg["n_step"]    # starea urmatoare e peste n decizii (n=1 la dqn clasic)
        self.target_update = cfg["target_update"]
        self.double = cfg["double"]
        self.learn_steps = 0

        network = DuelingQNetwork if cfg["dueling"] else QNetwork
        self.online = network(N_ACTIONS, cfg["hidden"])     # reteaua care invata
        self.target = network(N_ACTIONS, cfg["hidden"])     # copia inghetata, pentru target
        
        self.online(np.zeros((1, STATE_DIM), dtype=np.float32))
        self.target(np.zeros((1, STATE_DIM), dtype=np.float32))
        self.update_target()

        self.optimizer = optimizers.Adam(cfg["lr"])
        self.huber = losses.Huber(reduction="none")     # cate un loss pentru fiecare experienta
        # am ales functia de loss Huber pentru ca e mai stabila decat mse

    # actiunea agentului se alege folosind reteaua online, cu epsilon-greedy ul definit maai sus
    def act(self, obs, mask, eps):
        return self.online.act(obs, mask, eps)

    # actualizarea retelei target cu greutatile retelei online, la fiecare target_update pasi de invatare stabiliti
    def update_target(self):
        self.target.set_weights(self.online.get_weights())

    # functia de calcul a targetului pt reteaua online, folosind reteaua target si vectorul de masti pt a exclude actiunile nepermise de mediu
    @tf.function
    def compute_targets(self, rewards, next_states, next_masks, dones):
        # folosim reteaua target pentru a calcula Q(s',a') pentru toate actiunile, apoi alegem cea mai buna dintre actiunile permise de vectorul de masti
        next_Q = self.target(next_states)
        next_Q = tf.where(next_masks, next_Q, -1e9)
        if self.double:
            # double dqn, in care reteaua online alege actiunea, iar reteaua target o evalueaza
            next_online = tf.where(next_masks, self.online(next_states), -1e9)
            next_actions = tf.argmax(next_online, axis=1, output_type=tf.int32)
            next_index = tf.stack([tf.range(tf.shape(next_actions)[0]), next_actions], axis=1)
            best_next_Q = tf.gather_nd(next_Q, next_index)
        else:
            best_next_Q = tf.reduce_max(next_Q, axis=1)
        # dqn clasic: y = r + gamma * max_a' Q_target(s',a')
        # dqn double: y = r + gamma * Q_target(s', argmax_a' Q_online(s',a'))
        # daca starea e terminala, y = r
        # la n-step, r e suma recompenselor din n decizii, iar gamma devine gamma^n
        return rewards + (1 - dones) * self.gamma_n * best_next_Q

    # antrenarea retelei online folosind un batch de experiente din replay buffer
    # la acest pas calculam si loss-ul si gradientii pentru reteaua online
    @tf.function
    def train_step(self, states, next_states, actions, rewards, next_masks, dones, weights):
        y = self.compute_targets(rewards, next_states, next_masks, dones)

        # q_pred e Q(s,a) pentru toate actiunile, iar selected_q e Q(s,a) doar pentru actiunile alese de agent in experienta respectiva
        with tf.GradientTape() as tape: 
            q_pred = self.online(states)
            action_index = tf.stack([tf.range(tf.shape(actions)[0]), actions], axis=1)
            selected_q = tf.gather_nd(q_pred, action_index)
            td_errors = y - selected_q
            # fiecare experienta are loss-ul ei, inmultit cu ponderea ei, si abia apoi facem media
            # la buffer-ul uniform toate ponderile sunt 1
            loss = tf.reduce_mean(weights * self.huber(y[:, None], selected_q[:, None]))

        # gradienti
        grads = tape.gradient(loss, self.online.trainable_variables)
        grads = [tf.clip_by_norm(g, 5.0) for g in grads]
        self.optimizer.apply_gradients(zip(grads, self.online.trainable_variables))
        return loss, td_errors

    # functia de invatare primeste un batch de experiente din replay buffer si apeleaza functia de antrenare
    # la fiecare target_update pasi de invatare, actualizam reteaua target cu greutatile retelei online
    # weights sunt ponderile de la per, iar td_errors raman salvate ca sa actualizam prioritatile
    def learn(self, batch, weights=None):
        if weights is None:
            weights = np.ones(len(batch[0]), dtype=np.float32)
        loss, td_errors = self.train_step(*[tf.convert_to_tensor(x) for x in (*batch, weights)])
        self.td_errors = td_errors.numpy()
        self.learn_steps += 1
        if self.learn_steps % self.target_update == 0:
            self.update_target()
        return float(loss)

    # salvam greutatile cu numpy
    def save(self, path):
        np.savez(path, *self.online.get_weights())

    # incarcam greutatile cu numpy si actualizam reteaua target
    def load(self, path):
        with np.load(path) as saved:
            self.online.set_weights([saved[name] for name in saved.files])
        self.update_target()
