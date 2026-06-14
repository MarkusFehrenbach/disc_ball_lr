import pygame

# Use the top-level `config.py` at the repository root
import config
from policies import Policy, RandomPolicy, GreedyBallPolicy


class Team:
    def __init__(self, name: str, abbreviation: str) -> None:
        self.name = name
        self.abbreviation = abbreviation
        self.policy: Policy = RandomPolicy()

        self.disc_surf = self._prerender_disc_surf()

    def _prerender_disc_surf(self) -> pygame.Surface:
        radius = config.DISC_RADIUS
        size = radius * 2
        surf = pygame.Surface((size, size), pygame.SRCALPHA)
        return surf

    def get_start_positions(self, left_side: bool = True) -> list[tuple]:
        w = config.FIELD_WIDTH
        h = config.FIELD_HEIGHT

        positions_factors = [
            (0.05, 0.5),
            (0.21, 0.35),
            (0.21, 0.65),
            (0.38, 0.25),
            (0.38, 0.75),
        ]

        if left_side:
            positions = [(factor[0] * w, factor[1] * h) for factor in positions_factors]
        else:
            positions = [((1.0 - factor[0]) * w, factor[1] * h) for factor in positions_factors]
        return positions

    def get_disc_surf(self) -> pygame.Surface:
        return self.disc_surf

class TeamGer(Team):
    def __init__(self) -> None:
        super().__init__("Germany", "GER")
        self.policy = GreedyBallPolicy()

    def _prerender_disc_surf(self) -> pygame.Surface:
        surf = super()._prerender_disc_surf()
        radius = config.DISC_RADIUS
        center = (radius, radius)

        pygame.draw.circle(surf, (240, 240, 240), center, radius)
        pygame.draw.circle(surf, (0, 0, 0), center, radius, 3)

        return surf
    

class TeamFra(Team):
    def __init__(self) -> None:
        super().__init__("France", "FRA")
        self.policy = GreedyBallPolicy()

    def _prerender_disc_surf(self) -> pygame.Surface:
        surf = super()._prerender_disc_surf()
        radius = config.DISC_RADIUS
        center = (radius, radius)

        pygame.draw.circle(surf, (26, 58, 117), center, radius)
        pygame.draw.circle(surf, (240, 240, 240), center, radius, 3)

        return surf