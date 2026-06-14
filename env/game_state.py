from physics import PhysicsWorld
import config as config

import numpy as np

class GameState:
    physics: PhysicsWorld
    max_turns: int
    turn_count: int
    score: dict
    current_team: str
    num_discs_per_team: int
    goal_scored: str | None
    is_terminated: bool

    # --- Setup --- #
    def __init__(self, num_discs_per_team: int, max_turns: int):
        self.num_discs_per_team = num_discs_per_team
        self.max_turns = max_turns

        self.turn_count = 1
        self.score = {"a": 0, "b": 0}
        self.current_team = "b"
        self.is_terminated = False

    
    def reset(self):
        self.score = {"a": 0, "b": 0}
        self.current_team = "a"
        self.turn_count = 1
        self.goal_scored = None
        self.is_terminated = False

    def _default_positions(self) -> dict[str, tuple]:
        w = config.FIELD_WIDTH
        h = config.FIELD_HEIGHT
        
        positions = {
            "ball": (0.5 * w, 0.5 * h),
            "discs_a": [],
            "discs_b": []
        }

        disc_positions_factors = [
            (0.05, 0.5),
            (0.21, 0.35),
            (0.21, 0.65),
            (0.38, 0.25),
            (0.38, 0.75),
        ]
        for i in range(self.num_discs_per_team):
            positions["discs_a"].append((
                disc_positions_factors[i][0] * w,
                disc_positions_factors[i][1] * h,
            ))
            positions["discs_b"].append((
                (1.0 - disc_positions_factors[i][0]) * w,
                disc_positions_factors[i][1] * h,
            ))

        return positions

    def advance_turn(self):
        if self.is_terminated:
            return
        
        self.turn_count += 1

        if self.current_team == "a":
            self.current_team = "b"
        else:
            self.current_team = "a"
    
    def to_observation(self, physics: PhysicsWorld, left_side: bool = True):
        if left_side:
            obs = [
                self._get_normalized_x(physics.ball.position.x),
                self._get_normalized_y(physics.ball.position.y),
            ]
            obs += [
                v for pos in physics.get_disc_positions("a") for v in (
                    self._get_normalized_x(pos.x), self._get_normalized_y(pos.y)
                )
            ] + [
                v for pos in physics.get_disc_positions("b") for v in (
                    self._get_normalized_x(pos.x), self._get_normalized_y(pos.y)
                )
            ]
        else:
            obs = [
                -self._get_normalized_x(physics.ball.position.x),
                self._get_normalized_y(physics.ball.position.y),
            ]
            obs += [
                v for pos in physics.get_disc_positions("b") for v in (
                    -self._get_normalized_x(pos.x), self._get_normalized_y(pos.y)
                )
            ] + [
                v for pos in physics.get_disc_positions("a") for v in (
                    -self._get_normalized_x(pos.x), self._get_normalized_y(pos.y)
                )
            ]
        
        return np.array(obs)

    def _get_normalized_x(self, x: float):
        scale = 0.5 * config.FIELD_WIDTH
        return x / scale - 1.0
    
    def _get_normalized_y(self, y: float):
        center_y = 0.5 * config.FIELD_HEIGHT
        scale = 0.5 * config.FIELD_WIDTH
        return (y - center_y) / scale
    
    @property
    def observation_size(self) -> int:
        return 2 + 4 * self.num_discs_per_team

    def get_score(self) -> dict:
        return dict(self.score)
    
    def is_done(self) -> bool:
        return self.is_terminated or (self.turn_count > self.max_turns)