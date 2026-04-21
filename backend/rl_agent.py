import numpy as np
import os

class QLearningAgent:
    def __init__(self, state_space_size=7920, max_actions=12):
        self.state_space_size = state_space_size
        self.max_actions = max_actions
        
        self.alpha = 0.1
        self.gamma = 0.95
        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.995
        
        self.total_episodes = 0
        self.avg_reward = 0.0
        
        self.q_table = np.zeros((self.state_space_size, self.max_actions))

    def get_state_index(self, state_tuple):
        t, e, p, u = state_tuple
        # dims: 24, 5, 11, 6
        return t * (5 * 11 * 6) + e * (11 * 6) + p * 6 + u

    def choose_action(self, state_idx, valid_actions):
        if np.random.rand() < self.epsilon:
            return np.random.choice(valid_actions)
        else:
            q_values = self.q_table[state_idx, valid_actions]
            best_action_idx = np.argmax(q_values)
            return valid_actions[best_action_idx]

    def choose_best_action(self, state_idx, valid_actions):
        q_values = self.q_table[state_idx, valid_actions]
        best_action_idx = np.argmax(q_values)
        return valid_actions[best_action_idx]

    def update(self, state_idx, action, reward, next_state_idx, done):
        best_next_q = np.max(self.q_table[next_state_idx]) if not done else 0
        td_target = reward + self.gamma * best_next_q
        td_error = td_target - self.q_table[state_idx, action]
        self.q_table[state_idx, action] += self.alpha * td_error

    def decay_epsilon(self):
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    def save_model(self, path="backend/q_table.npy"):
        np.save(path, self.q_table)

    def load_model(self, path="backend/q_table.npy"):
        if os.path.exists(path):
            self.q_table = np.load(path)
            return True
        return False

    def get_stats(self):
        non_zero = np.count_nonzero(self.q_table)
        return {
            "epsilon": self.epsilon,
            "total_episodes": self.total_episodes,
            "avg_reward": float(self.avg_reward),
            "q_table_shape": list(self.q_table.shape),
            "non_zero_q_values": int(non_zero)
        }

    def reset(self):
        self.q_table = np.zeros((self.state_space_size, self.max_actions))
        self.epsilon = 1.0
        self.total_episodes = 0
        self.avg_reward = 0.0
