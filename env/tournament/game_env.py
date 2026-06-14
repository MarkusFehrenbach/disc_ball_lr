from typing import Any, SupportsFloat
from enum import IntEnum, auto
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import math

import config
from game import Game
from game_state import GameState
from teams import Team
from policies import Policy, GreedyBallPolicy, IdlePolicy

class TrainingPhase(IntEnum):
    PHASE_1 = auto()
    PHASE_2 = auto()
    PHASE_3 = auto()
    PHASE_4 = auto()
    PHASE_5 = auto()
    PHASE_6 = auto()
    PHASE_7 = auto()
    PHASE_8 = auto()

PHASE_DISC_COUNT = {
    TrainingPhase.PHASE_1: 1,
    TrainingPhase.PHASE_2: 1,
    TrainingPhase.PHASE_3: 1,
    TrainingPhase.PHASE_4: 2,
    TrainingPhase.PHASE_5: 3,
    TrainingPhase.PHASE_6: 4,
    TrainingPhase.PHASE_7: 5,
    TrainingPhase.PHASE_8: 5,
}

def decode_action(action: np.ndarray, num_discs: int) -> tuple[int, float, float]:
    pairs = action.reshape(num_discs, 2)
    disc_idx = int(np.argmax(pairs[:, 1]))
    angle = float(pairs[disc_idx, 0])
    power = float(pairs[disc_idx, 1])
    return disc_idx, angle, power

def _sample_fixed() -> dict[str, Any]:
    w, h = config.FIELD_WIDTH, config.FIELD_HEIGHT

    disc_x = 0.65 * w
    disc_y = 0.5 * h
    ball_x = 0.78 * w
    ball_y = 0.5 * h
    return {
        "ball": (ball_x, ball_y),
        "a": [(disc_x, disc_y)],
        "b": _parked_position("b", 1),
    }

def _sample_opponent_half(num_discs: int) -> dict[str, Any]:
    import random
    w, h = config.FIELD_WIDTH, config.FIELD_HEIGHT
    margin = 1.5 * config.DISC_RADIUS
    
    disc_x = random.uniform(0.55 * w, 0.85 * w)
    disc_y = random.uniform(margin, h - margin)
    ball_x = random.uniform(disc_x + margin, 0.95 * w)
    ball_y = random.uniform(margin, h - margin)

    return {
        "ball": (ball_x, ball_y),
        "a": [(disc_x, disc_y)] + _parked_position("a", num_discs - 1),
        "b": _parked_position("b", num_discs),
    }

def _parked_position(team: str, num_discs: int) -> list[tuple]:
    return []


class SoccerEnv(gym.Env):
    def __init__(
            self,
            phase: TrainingPhase = TrainingPhase.PHASE_1,
            opponent_policy: Policy | None = None,
            use_kickoff: bool = False,
    ) -> None:
        super().__init__()

        self.phase = phase
        self.use_kickoff = use_kickoff
        self.num_discs_per_team = PHASE_DISC_COUNT[phase]

        # Opponent
        passive_phases = (TrainingPhase.PHASE_1, TrainingPhase.PHASE_2)
        if phase in passive_phases:
            self.opponent_policy = IdlePolicy()
        else:
            self.opponent_policy = opponent_policy or GreedyBallPolicy()

        # Teams
        self.team_agent = Team("agent", "AGT")
        self.team_opponent = Team("opponent", "OPT")
        if self.opponent_policy:
            self.team_opponent.policy = self.opponent_policy

        self.game = Game(
            self.team_agent,
            self.team_opponent,
            training_mode=True
        )

        action_size = 2 * self.num_discs_per_team
        self.action_space = spaces.Box(
            low=np.zeros((action_size,), dtype=np.float32),
            high=np.ones((action_size,), dtype=np.float32),
            dtype=np.float32
        )

        obs_size = 2 + 4 * self.num_discs_per_team
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(obs_size, ), dtype=np.float32
        )

        self._episode_steps: int = 0
        self._max_episode_steps: int = 200
        self._use_shaping = phase not in (TrainingPhase.PHASE_8,)
    
    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[Any, dict[str, Any]]:
        super().reset(seed=seed, options=None)
        self.game.reset()
        self._episode_steps = 0

        if self.game.state.current_team != "a":
            self._run_opponent_turn()
        
        obs = self.game.state.to_observation(self.game.physics)
        return obs, {}
    
    # def step(self, action: Any) -> tuple[Any, SupportsFloat, bool, bool, dict[str, Any]]:
    #     assert not self.game.state.is_done()

        
    
    def _run_opponent_turn(self):
        pass