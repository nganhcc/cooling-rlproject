import numpy as np
import gymnasium as gym
from .BaseAgent import BaseAgent


class RuleBasedAgent(BaseAgent):
    def __init__(self, env: gym.Env, n_racks=3):
        super().__init__(env, n_racks)
        self.kp_ac = 0.25
        self.kp_fan = 0.1
        self.T_RACK_TARGET = 24.0
        self.T_ROOM_TARGET = 22.0

    def get_action(self, obs: np.ndarray) -> np.ndarray:
        T_room = obs[0]
        T_racks = obs[2 : 2 + self.n_racks]
        T_rack_max = np.max(T_racks)

        # AC bi anh huowng boi nhiet do max cua rack va nhiet do phong
        ac_error = (T_rack_max - self.T_RACK_TARGET) + (
            T_room - self.T_ROOM_TARGET
        ) * 0.5
        ac_action = self.kp_ac * ac_error

        fan_error = T_rack_max - self.T_RACK_TARGET
        fan_action = self.kp_fan * fan_error

        ac = np.clip(ac_action, 0.0, 1.0)
        fan = np.clip(fan_action, 0.0, 1.0)

        return np.array([fan, ac], dtype=np.float32)
