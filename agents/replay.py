import collections

import numpy as np

class ReplayBuffer:
    # memoria agentului: pastreaza ultimele "size" experiente si returneaza un batch random
    # codul de la ReplayBuffer din laboratorul 6, la care am adaugat un vector de masti pentru a stoca care actiuni sunt permise in starea urmatoare

    def __init__(self, size, state_dim, n_actions, seed=None):
        self.memory_size = size
        self.memory_counter = 0      # cate experiente am salvat in total
        self.rng = np.random.default_rng(seed) # generator de nr aleatoare cu seed, pentru reproducerea rezultatelor

        self.state_memory = np.zeros((size, state_dim), dtype=np.float32)
        self.next_state_memory = np.zeros((size, state_dim), dtype=np.float32)
        self.action_memory = np.zeros(size, dtype=np.int32)
        self.reward_memory = np.zeros(size, dtype=np.float32)
        self.next_mask_memory = np.zeros((size, n_actions), dtype=bool)
        self.done_memory = np.zeros(size, dtype=np.float32)


    def store(self, state, next_state, action, reward, next_mask, done):
        index = self.memory_counter % self.memory_size      # cand e plin, scriem peste cea mai veche
        self.state_memory[index] = state
        self.next_state_memory[index] = next_state
        self.action_memory[index] = action
        self.reward_memory[index] = reward
        self.next_mask_memory[index] = next_mask
        self.done_memory[index] = float(done)
        self.memory_counter += 1

    def sample(self, batch_size):
        max_memory = min(self.memory_counter, self.memory_size)
        batch = self.rng.integers(max_memory, size=batch_size)
        
        return (
            self.state_memory[batch],
            self.next_state_memory[batch],
            self.action_memory[batch],
            self.reward_memory[batch],
            self.next_mask_memory[batch],
            self.done_memory[batch],
        )


# sumtree este structura de date folosita la per, pt a putea extrage experiente proportional cu prioritatea lor
class SumTree:
    # frunzele tin prioritatile experientelor, iar fiecare nod de deasupra tine suma celor doi copii
    # asa gasim repede o experienta proportional cu prioritatea ei

    def __init__(self, capacity):
        self.capacity = capacity
        self.tree = [0.0] * (2 * capacity - 1)      # lista simpla, mai rapida decat numpy cand citim cate un element
        self.data = np.zeros(capacity, dtype=object)
        self.write = 0

    # functia de adaugare a unei experiente in arbore, cu prioritatea ei
    def add(self, priority, data):
        idx = self.write + self.capacity - 1
        self.data[self.write] = data
        self.update(idx, priority)

        self.write += 1
        if self.write >= self.capacity:
            self.write = 0

    # functia care actualizeaza prioritatea unei experiente deja existente in arbore
    def update(self, idx, priority):
        self.tree[idx] = priority
        # recalculam suma la fiecare nod, altfel erorile de rotunjire se aduna in timp
        while idx != 0:
            idx = (idx - 1) // 2
            self.tree[idx] = self.tree[2 * idx + 1] + self.tree[2 * idx + 2]

    def get(self, s):
        idx = 0
        while True:
            left = 2 * idx + 1
            right = left + 1

            if left >= len(self.tree):
                break

            # daca in dreapta nu e nimic, mergem in stanga (sa nu ajungem la un loc gol)
            if s <= self.tree[left] or self.tree[right] == 0:
                idx = left
            else:
                s -= self.tree[left]
                idx = right

        data_idx = idx - self.capacity + 1
        return idx, self.tree[idx], self.data[data_idx]

    @property
    def total(self):
        return self.tree[0]


# Prioritized Experience Replay
class PERBuffer:
    # experientele la care agentul greseste mai mult sunt alese mai des

    def __init__(self, capacity, alpha=0.6, seed=None):
        self.tree = SumTree(capacity)
        self.capacity = capacity
        self.alpha = alpha
        self.max_priority = 1.0
        self.memory_counter = 0
        self.rng = np.random.default_rng(seed)

    def store(self, state, next_state, action, reward, next_mask, done):
        transition = (state, next_state, action, reward, next_mask, done)
        # prioritatea initiala e cea mai mare, astfel incat experienta sa fie aleasa sigur macar o data
        priority = self.max_priority ** self.alpha
        self.tree.add(priority, transition)
        self.memory_counter += 1

    def sample(self, batch_size, beta=0.4):
        batch = []
        priorities = []
        idxs = []

        # extragem experiente proportional cu prioritatea lor, impartind intervalul [0, total] in batch_size segmente egale
        segment = self.tree.total / batch_size
        for i in range(batch_size):
            s = self.rng.uniform(segment * i, segment * (i + 1))
            idx, p, data = self.tree.get(s)
            batch.append(data)
            priorities.append(p)
            idxs.append(idx)

        # batchul este un tuplu de liste, fiind cel obtinut mai sus
        # convertim fiecare lista intr-un array numpy, pentru a putea fi folosit de agent
        states, next_states, actions, rewards, next_masks, dones = map(np.array, zip(*batch))

        # calculul ponderilor pentru fiecare experienta
        size = min(self.memory_counter, self.capacity)
        probs = np.array(priorities) / self.tree.total
        weights = (size * probs) ** (-beta)
        weights = weights / weights.max()

        return (
            states.astype(np.float32),
            next_states.astype(np.float32),
            actions.astype(np.int32),
            rewards.astype(np.float32),
            next_masks.astype(bool),
            dones.astype(np.float32),
            np.array(idxs),
            weights.astype(np.float32),
        )

    # functia care actualizeaza prioritatile experientelor dupa ce agentul a invatat din ele
    def update_priorities(self, idxs, td_errors):
        td_errors = np.abs(td_errors) + 1e-5
        for idx, err in zip(idxs.tolist(), td_errors.tolist()):
            self.tree.update(idx, err ** self.alpha)
            self.max_priority = max(self.max_priority, err)


# multi-step buffer (n-step return)
class MultiStepBuffer:
    # aduna recompensele din n decizii la rand si salveaza rezultatul in buffer-ul primit (uniform sau PER)
    # diferenta fata de laborator este ca fiecare tren are fereastra lui si se face un obiect nou la fiecare episod,
    # ca sa nu amestecam trenurile sau episoadele. Cu n_step=1, experientele trec neschimbate

    def __init__(self, buffer, n_step=3, gamma=0.99):
        self.buffer = buffer
        self.n_step = n_step
        self.gamma = gamma
        self.n_step_buffers = collections.defaultdict(collections.deque)    # dictionar de ferestre pt fiecare tren

    def store(self, train, state, next_state, action, reward, next_mask, done):
        # salvam experienta curenta in fereastra trenului respectiv
        window = self.n_step_buffers[train]
        window.append((state, next_state, action, reward, next_mask, done))

        # daca fereastra are lungimea n_step, calculam n-step return si salvam experienta in buffer
        if len(window) == self.n_step:
            self.store_first(window)

        # diferenta fata de laborator este ca aici la final salvam si ferestrele mai scurte, altfel pierdem ultimele decizii
        # ele se termina cu done, deci targetul e doar suma recompenselor si nu conteaza ca au mai putin de n pasi
        if done:
            while window:
                self.store_first(window)

    # functia care calculeaza n-step return si salveaza experienta in buffer
    def store_first(self, window):
        R = 0
        discount = 1
        for (_, _, _, reward_i, _, _) in window:
            R += reward_i * discount
            discount *= self.gamma

        # prima experienta din fereastra e cea care conteaza, restul sunt doar pentru calculul recompensei
        # ultima stare si masca sunt cele din ultima experienta, pentru ca agentul sa invete ce urmeaza dupa n pasi
        s_0, _, a_0, _, _, _ = window[0]
        _, s_n, _, _, mask_n, d_n = window[-1]
        self.buffer.store(s_0, s_n, a_0, R, mask_n, d_n)
        window.popleft()
