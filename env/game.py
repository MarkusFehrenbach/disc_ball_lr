from enum import IntEnum, auto
import math
import random
from typing import Any
import pymunk
from pymunk import Vec2d
import pygame
from time import sleep

from tournament.teams import Team
from physics import PhysicsWorld
from game_state import GameState
from renderer import Renderer
import config

class GamePhase(IntEnum):
    IDLE = auto()
    SIMULATING = auto()
    MOVE_BODIES = auto()
    CHOOSE_MOVE = auto()
    GOAL_SCORED_A = auto()
    GOAL_SCORED_B = auto()


class Game():

    def __init__(
            self,
            team_a: Team,
            team_b: Team,
            num_discs_per_team: int = config.NUM_DISCS_PER_TEAM,
            training_mode: bool = False,
            max_turns: int = 90
    ) -> None:
        self.teams = {
            "a": team_a,
            "b": team_b
        }
        self.training_mode = training_mode
        self.steps_per_frame = config.MAX_SUBSTEPS if training_mode else 1

        random.seed(2)

        self.physics = PhysicsWorld(num_discs_per_team)
        self.state = GameState(num_discs_per_team, max_turns)
        self.renderer = Renderer(team_a, team_b) if not training_mode else None

        self.running = True
        self.phase = GamePhase.CHOOSE_MOVE if training_mode else GamePhase.IDLE
        self.wait_time = 2.0  # in s

        if not self.training_mode:
            self.reset()
    
    def training_step(self) -> bool:
        if self.state.is_done():
            return False
        
        match self.phase:
            case GamePhase.IDLE:
                self.phase = GamePhase.CHOOSE_MOVE
            case GamePhase.SIMULATING:
                self._tick_physics()
            case GamePhase.MOVE_BODIES:
                self._tick_moving_bodies()
            case GamePhase.CHOOSE_MOVE:
                policy = self.teams[self.state.current_team].policy
                idx, angle, power = policy.select_action(
                    self.state.to_observation(self.physics, left_side=self.state.current_team == "a")
                )
                discs = self.physics.discs_a if self.state.current_team == "a" else self.physics.discs_b
                disc = discs[idx]
                if self.state.current_team == "b":
                    if angle < 0:
                        angle = -math.pi - angle
                    else:
                        angle = math.pi - angle
                self.apply_action(disc, angle, power)
            case GamePhase.GOAL_SCORED_A:
                return False
            case GamePhase.GOAL_SCORED_B:
                return False
        return False

    def step(self) -> bool:
        if not self.running or self.state.is_done():
            return False
        
        self._handle_events()
        
        match self.phase:
            case GamePhase.IDLE:
                if self.render:
                    self._draw()
                sleep(self.wait_time)
                self.phase = GamePhase.CHOOSE_MOVE
            case GamePhase.SIMULATING:
                self._tick_physics()
                if self.render:
                    self._draw()
            case GamePhase.MOVE_BODIES:
                self._tick_moving_bodies()
                if self.render:
                    self._draw()
            case GamePhase.CHOOSE_MOVE:
                policy = self.teams[self.state.current_team].policy
                if not policy:
                    discs = self.physics.discs_a if self.state.current_team == "a" else self.physics.discs_b
                    disc = random.choice(discs)
                    ball_pos = self.physics.ball.position
                    disc_pos = disc.position
                    diff_vec = ball_pos - disc_pos
                    angle = diff_vec.angle  # diff_vec.angle # random.uniform(0, 2 * math.pi)
                    power = 1.0 # random.uniform(0, config.MAX_IMPULSE)
                    self.apply_action(disc, angle, power)
                else:
                    idx, angle, power = policy.select_action(
                        self.state.to_observation(self.physics, left_side=self.state.current_team == "a")
                    )
                    discs = self.physics.discs_a if self.state.current_team == "a" else self.physics.discs_b
                    disc = discs[idx]
                    if self.state.current_team == "b":
                        if angle < 0:
                            angle = -math.pi - angle
                        else:
                            angle = math.pi - angle
                    self.apply_action(disc, angle, power)
            case GamePhase.GOAL_SCORED_A:
                self.state.advance_turn()
                self.state.current_team = "a"
                self.physics.ball.position = Vec2d(0.5 * config.FIELD_WIDTH, 0.5 * config.FIELD_HEIGHT)
                self.physics.ball.velocity *= 0
                self.physics.ball.angular_velocity *= 0
                team_start_positions = self.teams["a"].get_start_positions(left_side=True)
                for disc, start_position in zip(self.physics.discs_a, team_start_positions):
                    self.physics.start_move_to_target(disc, start_position, 400)
                team_start_positions = self.teams["b"].get_start_positions(left_side=False)
                for disc, start_position in zip(self.physics.discs_b, team_start_positions):
                    self.physics.start_move_to_target(disc, start_position, 400)
                self.phase = GamePhase.MOVE_BODIES
            case GamePhase.GOAL_SCORED_B:
                self.state.advance_turn()
                self.state.current_team = "b"
                self.physics.ball.position = Vec2d(0.5 * config.FIELD_WIDTH, 0.5 * config.FIELD_HEIGHT)
                self.physics.ball.velocity *= 0
                self.physics.ball.angular_velocity *= 0
                team_start_positions = self.teams["a"].get_start_positions(left_side=True)
                for disc, start_position in zip(self.physics.discs_a, team_start_positions):
                    self.physics.start_move_to_target(disc, start_position, 400)
                team_start_positions = self.teams["b"].get_start_positions(left_side=False)
                for disc, start_position in zip(self.physics.discs_b, team_start_positions):
                    self.physics.start_move_to_target(disc, start_position, 400)
                self.phase = GamePhase.MOVE_BODIES

        return True
    
    def apply_action(self, disc: pymunk.Body, angle: float, power: float) -> None:
        if self.phase != GamePhase.CHOOSE_MOVE:
            return
        
        self.physics.apply_impulse(disc, angle, power)
        self.phase = GamePhase.SIMULATING
    
    def _reset_positions(self, positions: dict[str, Any] | None = None):
        if positions:
            ball_pos = positions["ball"]
            team_a_pos = positions["a"]
            team_b_pos = positions["b"]
        else:
            ball_pos = (0.5 * config.FIELD_WIDTH, 0.5 * config.FIELD_HEIGHT)
            team_a_pos = self.teams["a"].get_start_positions(left_side=True)
            team_b_pos = self.teams["b"].get_start_positions(left_side=False)
        self.physics.reset(ball_pos, team_a_pos, team_b_pos)

    def reset(self, positions: dict[str, tuple] | None = None) -> None:
        self.state.reset()
        self.running = True
        self._reset_positions(positions)
        self.phase = GamePhase.IDLE
    
    @property
    def render(self) -> bool:
        return self.renderer is not None

    def _handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            
            if event.type == pygame.KEYDOWN:
                match event.key:
                    case pygame.K_ESCAPE:
                        self.running = False
                    case _:
                        pass

    def _tick_physics(self):
        for _ in range(self.steps_per_frame):
            self.physics.step()

            scoring_team = self._check_for_goal()
            if scoring_team:
                self.state.score[scoring_team] += 1
                self.phase = GamePhase.GOAL_SCORED_A if scoring_team == "a" else GamePhase.GOAL_SCORED_B
                break
        
            if self.physics.all_still():
                if self.physics.is_any_disc_in_goal():
                    self._find_free_spot_for_discs_in_goal()
                    self.phase = GamePhase.MOVE_BODIES
                else:
                    self.state.advance_turn()
                    self.phase = GamePhase.IDLE
                break
    
    def _tick_moving_bodies(self):
        for _ in range(self.steps_per_frame):
            self.physics.step_moving_bodies()

            if self.physics.all_still():
                self.state.advance_turn()
                self.phase = GamePhase.IDLE
                break
    
    def _check_for_goal(self) -> str | None:
            goal_event = self.physics.goal_event
            if not goal_event:
                return None
            return "b" if goal_event == "left" else "a"

    def _find_free_spot_for_discs_in_goal(self):
        disc_initial_positions = {}
        for disc in self.physics.discs_a + self.physics.discs_b:
            if self.physics.is_disc_in_left_goal(disc):
                disc_initial_positions[disc] = Vec2d(disc.position.x, disc.position.y)
                position_found = False
                i = 0
                disc_radius = config.DISC_RADIUS
                w, h = config.FIELD_WIDTH, config.FIELD_HEIGHT
                gw, gh = config.GOAL_WIDTH, config.GOAL_HEIGHT
                cx, cy = -w, 0.5 * h
                center = Vec2d(cx, cy)
                init_max_angle = (Vec2d(w + gw, 0.5 * (h - gh)) - center).angle
                while not position_found:
                    r = (1.15 + i * 0.05) * w
                    r_sqr = r ** 2
                    valid_intervals = [[init_max_angle, -init_max_angle]]
                    for body in self.physics.get_all_bodies():
                        if body is disc:
                            continue

                        body_radius = config.BALL_RADIUS if body is self.physics.ball else disc_radius
                        center_vec = (body.position - center)
                        a = center_vec.length
                        b = body_radius + disc_radius
                        if abs(a - r) > b:
                            continue
                        
                        init_angle = center_vec.angle
                        a_sqr = a ** 2
                        b_sqr = b ** 2
                        # b ** 2 = a ** 2 + r ** 2 - 2 * a * r * math.cos(angle)
                        delta_angle = math.acos((a_sqr + r_sqr - b_sqr) / (2 * a * r))
                        restricted_interval = [init_angle - delta_angle, init_angle + delta_angle]
                        new_valid_intervals = []
                        for interval in valid_intervals:
                            if restricted_interval[0] <= interval[0] and restricted_interval[1] >= interval[1]:
                                pass  # Do nothing (interval deleted) 
                            elif interval[0] < restricted_interval[0] and interval[1] > restricted_interval[1]:
                                new_valid_intervals.append([interval[0], restricted_interval[0]])
                                new_valid_intervals.append([restricted_interval[1], interval[1]])
                            elif interval[0] < restricted_interval[0] <= interval[1]:
                                new_valid_intervals.append([interval[0], restricted_interval[0]])
                            elif interval[0] <= restricted_interval[1] < interval[1]:
                                new_valid_intervals.append([restricted_interval[1], interval[1]])
                            else:
                                new_valid_intervals.append(interval)
                        valid_intervals = new_valid_intervals
                    
                    if len(valid_intervals) == 0:
                        i += 1
                        continue
                    else:
                        disc_angle = (disc.position - center).angle
                        best_angle = disc_angle
                        angle_diff = math.pi
                        for interval in valid_intervals:
                            if interval[0] <= disc_angle <= interval[1]:
                                best_angle = disc_angle
                                break
                            diff_0 = abs(interval[0] - disc_angle)
                            diff_1 = abs(interval[1] - disc_angle)
                            if min(diff_0, diff_1) < angle_diff:
                                if diff_0 < diff_1:
                                    angle_diff = diff_0
                                    best_angle = interval[0]
                                else:
                                    angle_diff = diff_1
                                    best_angle = interval[1]
                        target_position = center + Vec2d(r, 0).rotated(best_angle)
                        disc.position = target_position
                        self.phase = GamePhase.MOVE_BODIES
                        position_found = True
            elif self.physics.is_disc_in_right_goal(disc):
                disc_initial_positions[disc] = Vec2d(disc.position.x, disc.position.y)
                position_found = False
                i = 0
                disc_radius = config.DISC_RADIUS
                w, h = config.FIELD_WIDTH, config.FIELD_HEIGHT
                gw, gh = config.GOAL_WIDTH, config.GOAL_HEIGHT
                cx, cy = 2 * w, 0.5 * h
                center = Vec2d(cx, cy)
                init_max_angle = (Vec2d(-gw, 0.5 * (h - gh)) - center).angle
                init_max_angle = -math.pi - init_max_angle
                while not position_found:
                    r = (1.15 + i * 0.05) * w
                    r_sqr = r ** 2
                    valid_intervals = [[init_max_angle, -init_max_angle]]
                    for body in self.physics.get_all_bodies():
                        if body is disc:
                            continue

                        body_radius = config.BALL_RADIUS if body is self.physics.ball else disc_radius
                        center_vec = (body.position - center)
                        a = center_vec.length
                        b = body_radius + disc_radius
                        if abs(a - r) > b:
                            continue
                        
                        init_angle = center_vec.angle
                        init_angle = math.pi - init_angle if init_angle > 0 else - math.pi - init_angle
                        a_sqr = a ** 2
                        b_sqr = b ** 2
                        # b ** 2 = a ** 2 + r ** 2 - 2 * a * r * math.cos(angle)
                        delta_angle = math.acos((a_sqr + r_sqr - b_sqr) / (2 * a * r))
                        restricted_interval = [init_angle - delta_angle, init_angle + delta_angle]
                        new_valid_intervals = []
                        for interval in valid_intervals:
                            if restricted_interval[0] <= interval[0] and restricted_interval[1] >= interval[1]:
                                pass  # Do nothing (interval deleted) 
                            elif interval[0] < restricted_interval[0] and interval[1] > restricted_interval[1]:
                                new_valid_intervals.append([interval[0], restricted_interval[0]])
                                new_valid_intervals.append([restricted_interval[1], interval[1]])
                            elif interval[0] < restricted_interval[0] <= interval[1]:
                                new_valid_intervals.append([interval[0], restricted_interval[0]])
                            elif interval[0] <= restricted_interval[1] < interval[1]:
                                new_valid_intervals.append([restricted_interval[1], interval[1]])
                            else:
                                new_valid_intervals.append(interval)
                        valid_intervals = new_valid_intervals
                    
                    if len(valid_intervals) == 0:
                        i += 1
                        continue
                    else:
                        disc_angle = (disc.position - center).angle
                        disc_angle = math.pi - disc_angle if disc_angle > 0 else - math.pi - disc_angle
                        best_angle = disc_angle
                        angle_diff = math.pi
                        for interval in valid_intervals:
                            if interval[0] <= disc_angle <= interval[1]:
                                best_angle = disc_angle
                                break
                            diff_0 = abs(interval[0] - disc_angle)
                            diff_1 = abs(interval[1] - disc_angle)
                            if min(diff_0, diff_1) < angle_diff:
                                if diff_0 < diff_1:
                                    angle_diff = diff_0
                                    best_angle = interval[0]
                                else:
                                    angle_diff = diff_1
                                    best_angle = interval[1]
                        best_angle = math.pi - best_angle if best_angle > 0 else -math.pi - best_angle
                        target_position = center + Vec2d(r, 0).rotated(best_angle)
                        disc.position =  target_position
                        position_found = True

        for disc, initial_position in disc_initial_positions.items():
            target_position = Vec2d(disc.position.x, disc.position.y)
            disc.position = initial_position
            self.physics.start_move_to_target(disc, target_position)

    def _draw(self) -> None:
        if self.renderer:
            self.renderer.draw(self.state, self.physics)
            self.renderer.flip()
            self.renderer.tick()

