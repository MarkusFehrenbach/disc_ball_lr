import numpy as np
import random
import math

from pymunk import Vec2d

class Policy:
    def select_action(self, obs: np.ndarray) -> tuple[int, float, float]:
        raise NotImplementedError

class IdlePolicy(Policy):
    def select_action(self, obs: np.ndarray) -> tuple[int, float, float]:
        return 0, 0.0, 0.0

class RandomPolicy(Policy):
    def select_action(self, obs: np.ndarray) -> tuple[int, float, float]:
        disc_idx = random.randint(0, 4)
        angle = random.uniform(0, 2 * math.pi)
        power = random.uniform(0, 1.0)
        return disc_idx, angle, power

class GreedyBallPolicy(Policy):
    def select_action(self, obs: np.ndarray) -> tuple[int, float, float]:
        disc_idx = random.randint(0, 4)
        ball_pos = obs[0:2]
        disc_pos = obs[2 + 2 * disc_idx:4 + 2 * disc_idx]
        angle = math.atan2(ball_pos[1] - disc_pos[1], ball_pos[0] - disc_pos[0]) # random.uniform(0, 2 * math.pi)
        power = 1.0 # random.uniform(0, config.MAX_IMPULSE)
        return disc_idx, angle, power
    

class RLPolicy(Policy):
    def __init__(self, model) -> None:
        super().__init__()
        self.model = model

    def select_action(self, obs: np.ndarray) -> tuple[int, float, float]:
        disc_idx = random.randint(0, 4)
        ball_pos = obs[0:2]
        disc_pos = obs[2 + 2 * disc_idx:4 + 2 * disc_idx]
        angle = math.atan2(ball_pos[1] - disc_pos[1], ball_pos[0] - disc_pos[0]) # random.uniform(0, 2 * math.pi)
        power = 1.0 # random.uniform(0, config.MAX_IMPULSE)
        return disc_idx, angle, power