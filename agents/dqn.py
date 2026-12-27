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

class DQNAgent:
    def __init__(self, cfg):
        # variantele imbunatatite nu sunt scrise inca, deci oprim rularea ca sa nu antrenam din greseala un dqn clasic
        if cfg["double"] or cfg["dueling"] or cfg["per"] or cfg["n_step"] != 1:
            raise NotImplementedError("Deocamdata merge doar varianta dqn_clasic")

        # folosim hiperparametrii din config
        self.gamma = cfg["gamma"]
        self.target_update = cfg["target_update"]
        self.learn_steps = 0

        self.online = QNetwork(N_ACTIONS, cfg["hidden"])    # reteaua care invata
        self.target = QNetwork(N_ACTIONS, cfg["hidden"])    # copia inghetata, pentru target
        
        self.online(np.zeros((1, STATE_DIM), dtype=np.float32))
        self.target(np.zeros((1, STATE_DIM), dtype=np.float32))
        self.update_target()

        self.optimizer = optimizers.Adam(cfg["lr"])
        self.huber = losses.Huber()     # am ales functia de loss Huber pentru ca e mai stabila decat mse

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
        best_next_Q = tf.reduce_max(next_Q, axis=1)
        # formula de update Q-learning: Q(s,a) = r + gamma * max_a' Q(s',a') daca nu e stare terminala, altfel doar r
        return rewards + (1 - dones) * self.gamma * best_next_Q

    # antrenarea retelei online folosind un batch de experiente din replay buffer
    # la acest pas calculam si loss-ul si gradientii pentru reteaua online
    @tf.function
    def train_step(self, states, next_states, actions, rewards, next_masks, dones):
        y = self.compute_targets(rewards, next_states, next_masks, dones)

        # q_pred e Q(s,a) pentru toate actiunile, iar selected_q e Q(s,a) doar pentru actiunile alese de agent in experienta respectiva
        with tf.GradientTape() as tape:
            q_pred = self.online(states)
            action_index = tf.stack([tf.range(tf.shape(actions)[0]), actions], axis=1)
            selected_q = tf.gather_nd(q_pred, action_index)
            loss = self.huber(y, selected_q)

        # gradienti
        grads = tape.gradient(loss, self.online.trainable_variables)
        grads = [tf.clip_by_norm(g, 5.0) for g in grads]
        self.optimizer.apply_gradients(zip(grads, self.online.trainable_variables))
        return loss

    # functia de invatare primeste un batch de experiente din replay buffer si apeleaza functia de antrenare
    # la fiecare target_update pasi de invatare, actualizam reteaua target cu greutatile retelei online
    def learn(self, batch):
        loss = self.train_step(*[tf.convert_to_tensor(x) for x in batch])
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
