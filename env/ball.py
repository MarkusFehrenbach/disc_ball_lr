import math
import pymunk
import numpy as np
from pymunk.body import _BodyType
import config


class Ball(pymunk.Body):
    GRAVITY: float = 980.0
    MU_KINETIC: float = 0.25
    MU_ROLLING: float = 0.02
    MU_AIR: float = 0.8
    K_MAGNUS: float = 0.003

    def __init__(self) -> None:
        mass = config.BALL_MASS
        radius = config.BALL_RADIUS
        moment = pymunk.moment_for_circle(mass, 0, radius)
        super().__init__(mass, moment)

        self.omega = np.zeros(3, dtype=np.float64)
        self._I = 0.4 * mass * radius ** 2

        self.velocity_func = self._integrate_velocity
    
    def _integrate_velocity(
            self,
            body: pymunk.Body,
            gravity: tuple,
            damping: float,
            dt: float
        ):
        pymunk.Body.update_velocity(body, (0, 0), 0.0, dt)
    
    def step(self, dt: float):
        v = np.array([self.velocity.x, self.velocity.y], dtype=np.float64)
        r = config.BALL_RADIUS
        m = config.BALL_MASS
        g = self.GRAVITY

        v_contact = np.array([
            v[0] - self.omega[1] * r,
            v[1] + self.omega[0] * r
        ])

        slip_speed = np.linalg.norm(v_contact)
        v_speed = np.linalg.norm(v)

        F = np.zeros(2, dtype=np.float64)

        if slip_speed > 1.0:
            F -= self.MU_KINETIC * m * g * (v_contact / slip_speed)
        elif v_speed > 0.5:
            F -= self.MU_ROLLING * m * g * (v / v_speed)
        
        if v_speed > 0.5:
            F[0] += self.K_MAGNUS * self.omega[2] * v[1]
            F[1] += self.K_MAGNUS * self.omega[2] * v[0]
        
        v_new = v + (F / m) * dt
