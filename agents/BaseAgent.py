import numpy as np
import gymnasium as gym


class BaseAgent:
    def __init__(self, env: gym.Env, n_racks):
        self.env = env
        self.n_racks = n_racks
        print("Da tao base agent")

    def get_action(self, obs: np.ndarray) -> np.ndarray:
        raise NotImplementedError
