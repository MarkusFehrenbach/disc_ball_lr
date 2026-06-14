import math
import pymunk
from pymunk import Vec2d
import config as config
from config import COLLISION


class PhysicsWorld:
    space: pymunk.Space
    ball: pymunk.Body
    ball_shape: pymunk.Circle
    discs_a: list[pymunk.Body] = []
    discs_b: list[pymunk.Body] = []
    shapes_a: list[pymunk.Circle] = []
    shapes_b: list[pymunk.Circle] = []
    num_players_per_team: int

    target_positions: dict[pymunk.Body, Vec2d] = {}

    def __init__(self, num_discs_per_team):
        self.num_players_per_team = num_discs_per_team

        self._create_space()
        self._create_walls()
        self._create_ball()
        for _ in range(self.num_players_per_team):
            body_a, shape_a = self._create_disc("a")
            body_b, shape_b = self._create_disc("b")
            self.discs_a.append(body_a)
            self.discs_b.append(body_b)
            self.shapes_a.append(shape_a)
            self.shapes_b.append(shape_b)
        self._setup_collision_handlers()
    
    # --- Setup --- #
    def _create_space(self):
        self.space = pymunk.Space()
        self.space.gravity = (0, 0)
        self.space.damping = config.DAMPING_FACTOR

    def _create_walls(self):
        static_body = self.space.static_body
        w = config.FIELD_WIDTH
        h = config.FIELD_HEIGHT
        t = 20
        gw = config.GOAL_WIDTH
        gh = config.GOAL_HEIGHT
        goal_top = 0.5 * (h - gh)
        goal_bottom = 0.5 * (h + gh)

        walls = [
            pymunk.Segment(static_body, (-t, -t), (w + t, -t), t),
            pymunk.Segment(static_body, (w + t, -t), (w + t, goal_top - t), t),
            pymunk.Segment(static_body, (w + t, goal_top - t), (w + gw + t, goal_top - t), t),
            pymunk.Segment(static_body, (w + gw + t, goal_top - t), (w + gw + t, goal_bottom + t), t),
            pymunk.Segment(static_body, (w + gw + t, goal_bottom + t),(w + t, goal_bottom + t), t),
            pymunk.Segment(static_body, (w + t, goal_bottom + t), (w + t, h + t), t),
            pymunk.Segment(static_body, (w + t, h + t), (-t, h + t), t),
            pymunk.Segment(static_body, (-t, h + t), (-t, goal_bottom + t), t),
            pymunk.Segment(static_body, (-t, goal_bottom + t), (-gw - t, goal_bottom + t), t),
            pymunk.Segment(static_body, (-gw - t, goal_bottom + t), (-gw - t, goal_top - t), t),
            pymunk.Segment(static_body, (-gw - t, goal_top - t), (-t, goal_top - t), t),
            pymunk.Segment(static_body, (-t, goal_top - t), (-t, -t), t),
        ]

        for wall in walls:
            wall.elasticity = config.WALL_ELASTICITY
            wall.friction = config.WALL_FRICTION
            wall.filter = pymunk.ShapeFilter(categories=0b01)
            self.space.add(wall)
        
        self._create_goal_sensor(left_goal=True)
        self._create_goal_sensor(left_goal=False)
        
    def _create_goal_sensor(self, left_goal: bool):
        w = config.FIELD_WIDTH
        h = config.FIELD_HEIGHT
        gh = config.GOAL_HEIGHT
        size = 2 * config.BALL_RADIUS
        t = 20
        goal_top = 0.5 * (h - gh)
        goal_bottom = 0.5 * (h + gh)
        sensor_x = -size - t if left_goal else w + size + t

        sensor = pymunk.Segment(
            self.space.static_body,
            (sensor_x, goal_top + t),
            (sensor_x, goal_bottom - t),
            t
        )
        sensor.sensor = True
        sensor.collision_type = COLLISION.GOAL_LEFT if left_goal else COLLISION.GOAL_RIGHT 
        self.space.add(sensor)

    def _create_ball(self):
        moment = pymunk.moment_for_circle(config.BALL_MASS, 0, config.BALL_RADIUS)
        body = pymunk.Body(config.BALL_MASS, moment)

        shape = pymunk.Circle(body, config.BALL_RADIUS)
        shape.elasticity = config.BALL_ELASTICITY
        shape.friction = config.BALL_FRICTION
        shape.collision_type = COLLISION.BALL

        self.space.add(body, shape)
        self.ball = body
        self.ball_shape = shape

    def _create_disc(self, team: str):
        moment = pymunk.moment_for_circle(config.DISC_MASS, 0, config.DISC_RADIUS)
        body = pymunk.Body(config.DISC_MASS, moment)

        shape = pymunk.Circle(body, config.DISC_RADIUS)
        shape.elasticity = config.DISC_ELASTICITY
        shape.friction = config.DISC_FRICTION
        shape.collision_type = COLLISION.DISC

        self.space.add(body, shape)
        return body, shape

    def _setup_collision_handlers(self):
        self.goal_event = None

        self.space.on_collision(COLLISION.BALL, COLLISION.GOAL_LEFT, self._on_goal_left)
        self.space.on_collision(COLLISION.BALL, COLLISION.GOAL_RIGHT, self._on_goal_right)
        
    def _on_goal_left(self, arbiter, space, data) -> None:
        self.goal_event = "left"

    def _on_goal_right(self, arbiter, space, data) -> None:
        self.goal_event = "right"
        pass

    # --- Action --- #
    def apply_impulse(self, disc: pymunk.Body, angle: float, power: float):
        # Compute impulse in world coordinates and apply at the body's center.
        magnitude = power * config.MAX_IMPULSE
        impulse = Vec2d(math.cos(angle), math.sin(angle)) * magnitude
        print(f"impulse: ({impulse.x:.2f}, {impulse.y:.2f}), angle={math.degrees(angle):.2f}°")
        # Use world-point application so the impulse direction isn't affected
        # by the disc's current rotation (which would happen with local-point).
        disc.apply_impulse_at_world_point(impulse, disc.position)

    def start_move_to_target(
            self,
            body: pymunk.Body,
            position: tuple[float, float],
            velocity: float = 200.0
        ) -> None:
        body.filter = pymunk.ShapeFilter(mask=0x0b)
        self.space.reindex_shapes_for_body(body)
        self.target_positions[body] = Vec2d(position[0], position[1])
        direction = position - body.position
        if direction.length_squared > 0.0:
            body.velocity = direction.scale_to_length(velocity)
        body.angular_velocity *= 0

    # --- Simulation --- #
    def step(self):
        self.goal_event = None
        self.space.step(config.DT)

        # Ball physics
        fric = config.BALL_SLIDING_FRICTION
        if self.ball.velocity.length_squared > fric * fric:
            self.ball.velocity -= self.ball.velocity.normalized().scale_to_length(fric)
        else:
            self.ball.velocity *= 0

        fric = config.BALL_ROTATION_FRICTION
        if abs(self.ball.angular_velocity) > fric:
            if self.ball.angular_velocity > 0:
                self.ball.angular_velocity -= fric
            else:
                self.ball.angular_velocity += fric
        else:
            self.ball.angular_velocity = 0.0

        # Disc physics
        for body in self.discs_a + self.discs_b:
            fric = config.DISC_SLIDING_FRICTION
            if body.velocity.length_squared > fric * fric:
                body.velocity -= body.velocity.normalized().scale_to_length(fric)
            else:
                body.velocity *= 0
            
            fric = config.DISC_ROTATION_FRICTION
            if abs(body.angular_velocity) > fric:
                if body.angular_velocity > 0:
                    body.angular_velocity -= fric
                else:
                    body.angular_velocity += fric
            else:
                body.angular_velocity *= 0

    def step_moving_bodies(self) -> None:
        for body, target_position in list(self.target_positions.items()):
            velocity_sqr = body.velocity.length_squared
            distance_vec = target_position - body.position
            distance_sqr = distance_vec.length_squared
            if distance_sqr <= velocity_sqr * config.DT ** 2:
                body.position = target_position
                body.velocity *= 0
                body.filter = pymunk.ShapeFilter()
                del self.target_positions[body]
            else:
                body.position += config.DT * body.velocity

    def all_still(self) -> bool:
        if self.ball.velocity.length_squared != 0.0:
            return False
        if self.ball.angular_velocity != 0.0:
            return False
        
        for disc in self.discs_a + self.discs_b:
            if disc.velocity.length_squared != 0.0:
                return False
            if disc.angular_velocity != 0.0:
                return False
        
        return True
    
    def is_viable_drop_spot(self, disc: pymunk.Body) -> bool:
        disc_shape = next(iter(disc.shapes))
        for shape in [self.ball_shape] + self.shapes_a + self.shapes_b:
            if shape is disc_shape:
                continue
            if disc_shape.shapes_collide(shape):
                return False
        return True

    def reset(self, ball_pos: tuple, discs_a_pos: list[tuple], discs_b_pos: list[tuple]):
        self.ball.position = ball_pos
        self.ball.velocity *= 0
        self.ball.angular_velocity *= 0

        discs_a_positions = discs_a_pos[:self.num_players_per_team]
        for disc, position in zip(self.discs_a, discs_a_positions):
            disc.position = position
            disc.velocity *= 0
            disc.angular_velocity *= 0
        
        discs_b_positions = discs_b_pos[:self.num_players_per_team]
        for disc, position in zip(self.discs_b, discs_b_positions):
            disc.position = position
            disc.velocity *= 0
        
        for body in self.space.bodies:
            self.space.reindex_shapes_for_body(body)

    # --- Queries --- #
    def get_all_bodies(self) -> list[pymunk.Body]:
        return [self.ball] + self.discs_a + self.discs_b
    
    def get_all_discs(self) -> list[pymunk.Body]:
        return self.discs_a + self.discs_b

    def get_ball_position(self) -> tuple:
        return self.ball.position
    
    def get_disc_positions(self, team: str) -> list[pymunk.Vec2d]:
        if team == "a":
            return [disc.position for disc in self.discs_a]
        else:
            return [disc.position for disc in self.discs_b]

    def is_disc_in_left_goal(self, disc: pymunk.Body) -> bool:
        return disc.position.x < 0
    
    def is_disc_in_right_goal(self, disc: pymunk.Body) -> bool:
        return disc.position.x > config.FIELD_WIDTH
    
    def is_any_disc_in_goal(self) -> bool:
        for disc in self.discs_a + self.discs_b:
            if self.is_disc_in_left_goal(disc) or self.is_disc_in_right_goal(disc):
                return True
        return False