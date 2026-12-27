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
