import numpy as np
import math
import pygame
import pygame.gfxdraw

import config as config
from physics import PhysicsWorld
from tournament.teams import Team
from game_state import GameState
from helper import linear_interpolate_value

class Renderer:
    def __init__(self, team_a: Team, team_b: Team) -> None:
        self.team_a_abbr = team_a.abbreviation
        self.team_b_abbr = team_b.abbreviation

        pygame.init()
        self.width = config.SCREEN_WIDTH
        self.height = config.SCREEN_HEIGHT
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("Disc Soccer")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont(None, 36)

        # Prerenders
        self.ball_surface = self._prerender_ball()
        self.disc_surfaces = {
            "a": team_a.get_disc_surf(),
            "b": team_b.get_disc_surf()
        }
        self.field_surf = self._prerender_field()


    def draw(self, state: GameState, physics: PhysicsWorld):  
        self.screen.fill((50, 99, 23))
        self.screen.blit(self.field_surf, (0, 0))
        self._draw_discs(physics)
        self._draw_ball(physics)
        self._draw_score(state)
        w = config.FIELD_WIDTH
        r = 1.15 * w
        size = 2 * r
        surf = pygame.Surface((size, size), pygame.SRCALPHA)
        pygame.draw.circle(surf, (0, 0, 0), (r, r), r, width=2)
        self.screen.blit(surf, (config.FIELD_OFFSET_X + 2 * w - r, config.FIELD_OFFSET_Y + config.FIELD_HEIGHT // 2 - r))
        self.screen.blit(surf, (config.FIELD_OFFSET_X - w - r, config.FIELD_OFFSET_Y + config.FIELD_HEIGHT // 2 - r))

    def _prerender_ball(self):
        radius = config.BALL_RADIUS
        size = radius * 2
        surf = pygame.Surface((size, size), pygame.SRCALPHA)
        center = (radius, radius)

        pygame.draw.circle(surf, (240, 240, 240), center, radius)

        for r in range(radius, 0, -2):
            alpha = int(90 * (r / radius) ** 2)
            shade = pygame.Surface((size, size), pygame.SRCALPHA)
            pygame.draw.circle(shade, (0, 0, 0, alpha), center, r)
            surf.blit(shade, (0, 0))
        
        self._draw_soccer_patches(surf, center, radius)
        hl_x = int(radius * 0.55)
        hl_y = int(radius * 0.35)
        hl_w = max(4, radius // 3)
        hl_h = max(3, radius // 4)
        hl_surf = pygame.Surface((size, size), pygame.SRCALPHA)
        pygame.draw.ellipse(
            hl_surf,
            (255, 255, 255, 180),
            (hl_x - hl_w // 2, hl_y - hl_h // 2, hl_w, hl_h)
        )
        surf.blit(hl_surf, (0, 0))

        return surf

    def _prerender_disc(self, color: tuple):
        radius = config.DISC_RADIUS
        size = radius * 2
        surf = pygame.Surface((size, size), pygame.SRCALPHA)
        center = (radius, radius)

        pygame.draw.circle(surf, color, center, radius)
        pygame.draw.circle(surf, (0, 0, 0, 80), center, radius, 3)

        return surf

    def _draw_soccer_patches(self, surf: pygame.Surface, center: tuple, radius: int):
        color = (30, 30, 30)
        cx, cy = center
        patch_r = int(radius * 0.22)

        self._draw_pentagon(surf, color, center, patch_r, rotation=90)

        for i in range(5):
            angle = math.radians(i * 72 - 90)
            dist = radius * 0.46
            x = cx + math.cos(angle) * dist
            y = cy + math.sin(angle) * dist
            self._draw_pentagon(surf, color, (int(x), int(y)), patch_r, rotation=90 + i * 72)

    def _draw_pentagon(
            self,
            surf: pygame.Surface,
            color: tuple,
            center: tuple,
            radius: int,
            rotation:float = 0.0
    ):
        cx, cy = center
        points = []
        for i in range(5):
            angle = math.radians(i * 72 + rotation)
            x = cx + math.cos(angle) * radius
            y = cy + math.sin(angle) * radius
            points.append((x, y))
        pygame.draw.polygon(surf, color, points)

    def _prerender_field(self):
        off_x, off_y = config.FIELD_OFFSET_X, config.FIELD_OFFSET_Y
        w, h = config.FIELD_WIDTH, config.FIELD_HEIGHT
        dark_green = (50, 99, 23)
        light_green = (61, 117, 30)
        
        surf = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        surf.fill(dark_green)
        base_surf = surf.subsurface(((off_x, off_y), (w, h)))
        for i in range(8):
            pygame.draw.rect(base_surf, light_green, (((2 * i + 1) * w // 17, 0), (w // 17, h)))

        line_surf, line_position = self._prerender_lines()
        surf.blit(line_surf, line_position)

        self._prerender_grass(base_surf)

        goals_surf = self._prerender_goals()
        surf.blit(goals_surf, (0, 0))

        border_surfs, border_positions = self._prerender_borders()
        for border, position in zip(border_surfs, border_positions):
            surf.blit(border, position)

        return surf

    def _prerender_grass(self, base_surf: pygame.Surface):
        w, h = config.FIELD_WIDTH, config.FIELD_HEIGHT
        max_adjust = 40

        brightness = self._generate_brightness()
        adjustment = (brightness * max_adjust).astype(np.int16)
        brighten = np.clip(adjustment, 0, 255).astype(np.uint8)
        darken = np.clip(-adjustment, 0, 255).astype(np.uint8)

        brighten_rgb = np.stack([brighten, brighten, brighten], axis=2)
        darken_rgb = np.stack([darken, darken, darken], axis=2)

        brighten_surf = pygame.Surface((w, h))
        darken_surf = pygame.Surface((w, h))

        pygame.surfarray.blit_array(brighten_surf, brighten_rgb)
        pygame.surfarray.blit_array(darken_surf, darken_rgb)

        base_surf.blit(brighten_surf, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
        base_surf.blit(darken_surf, (0, 0), special_flags=pygame.BLEND_RGB_SUB)

    def _generate_brightness(self):
        from noise import pnoise2

        w = config.FIELD_WIDTH
        h = config.FIELD_HEIGHT

        scale = 0.03
        octaves = 6
        persistence = 1.0
        lacunarity = 2.0
        base = 0

        noise_fn = np.vectorize(
            lambda x, y: pnoise2(
                x * scale,
                y * scale,
                octaves=octaves,
                persistence=persistence,
                lacunarity=lacunarity,
                base=base
            )
        )

        xs = np.arange(w)
        ys = np.arange(h)
        grid = noise_fn(*np.meshgrid(xs, ys, indexing="ij"))
        return grid.astype(np.float32)

    def _prerender_borders(self):
        borders = []
        positions = []

        off_x = config.FIELD_OFFSET_X
        off_y = config.FIELD_OFFSET_Y
        w = config.FIELD_WIDTH
        h = config.FIELD_HEIGHT
        g_h = config.GOAL_HEIGHT

        wall_t = config.WALL_THICKNESS

        interpolate_t = [0.0, 0.65, 0.9]
        interpolate_hue = [240.0, 58.0, 120.0]

        # Top and bottom borders
        long_border_width = w + 2 * wall_t
        long_border_points = [
            (0, 0),
            (long_border_width, 0),
            (w + wall_t, wall_t),
            (wall_t, wall_t),
        ]

        top_border_surf = pygame.Surface((long_border_width, wall_t), pygame.SRCALPHA)
        for y in range(wall_t):
            t = float(y) / wall_t
            color = tuple([int(linear_interpolate_value(interpolate_t, interpolate_hue, t))] * 3)
            pygame.draw.line(top_border_surf, color, (0, y), (long_border_width, y))
        bottom_border_surf = top_border_surf.copy()

        mask_surf = pygame.Surface((long_border_width, wall_t), pygame.SRCALPHA)
        pygame.draw.polygon(mask_surf, (255, 255, 255, 255), long_border_points)

        top_border_surf.blit(mask_surf, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
        rotated_mask_surf = pygame.transform.flip(mask_surf, flip_x=False, flip_y=True)
        bottom_border_surf.blit(rotated_mask_surf, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)

        borders.append(top_border_surf)
        positions.append((off_x - wall_t, off_y - wall_t))
        borders.append(bottom_border_surf)
        positions.append((off_x - wall_t, off_y + h))

        # Left and right borders
        short_border_height = (h - g_h) // 2 + wall_t
        short_border_points = [
            (0, 0),
            (wall_t, wall_t),
            (wall_t, short_border_height),
            (0, short_border_height),
        ]

        top_left_border_surf = pygame.Surface((wall_t, short_border_height), pygame.SRCALPHA)
        for x in range(wall_t):
            t = float(x) / wall_t
            color = tuple([int(linear_interpolate_value(interpolate_t, interpolate_hue, t))] * 3)
            pygame.draw.line(top_left_border_surf, color, (x, 0), (x, short_border_height))

        mask_surf = pygame.Surface((wall_t, short_border_height), pygame.SRCALPHA)
        pygame.draw.polygon(mask_surf, (255, 255, 255, 255), short_border_points)

        top_left_border_surf.blit(mask_surf, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
        top_right_border_surf = pygame.transform.flip(top_left_border_surf, flip_x=True, flip_y=False)
        bottom_left_border_surf = pygame.transform.flip(top_left_border_surf, flip_x=False, flip_y=True)
        bottom_right_border_surf = pygame.transform.flip(top_left_border_surf, flip_x=True, flip_y=True)
        borders.append(top_left_border_surf) 
        positions.append((off_x - wall_t, off_y - wall_t))
        borders.append(top_right_border_surf)
        positions.append((off_x + w, off_y - wall_t))
        borders.append(bottom_left_border_surf)
        positions.append((off_x - wall_t, off_y + (h + g_h) // 2))
        borders.append(bottom_right_border_surf)
        positions.append((off_x + w, off_y + (h + g_h) // 2))

        return borders, positions

    def _prerender_lines(self):
        off_x = config.FIELD_OFFSET_X
        off_y = config.FIELD_OFFSET_Y
        w = config.FIELD_WIDTH
        h = config.FIELD_HEIGHT
        g_h = config.GOAL_HEIGHT
        p_w = config.PENALTY_BOX_WIDTH
        p_h = config.PENALTY_BOX_HEIGHT

        line_width = config.LINE_WIDTH
        line_color = (240, 240, 240)
        smooth_scale = 4.0

        extended_field_surf = pygame.Surface((w + 2 * line_width, h), pygame.SRCALPHA)
        
        # Draw arcs
        arc_surf = pygame.Surface((smooth_scale * w, smooth_scale * h), pygame.SRCALPHA)
        sqrt2_2 = math.sqrt(2.0) * 0.5
        start_angle = -45
        end_angle = -start_angle
        r = p_h / 3
        cx, cy = p_w - sqrt2_2 * r, h / 2

        r *= smooth_scale
        cx *= smooth_scale
        cy *= smooth_scale
        scaled_linewidth = line_width * smooth_scale
        polygon_points = []
        steps = 200
        for t in range(steps+1):
            angle = math.radians((start_angle * (steps - t) + end_angle * t) / steps)
            x = cx + math.cos(angle) * (r + scaled_linewidth)
            y = cy + math.sin(angle) * (r + scaled_linewidth)
            polygon_points.append((x, y))
        
        for t in reversed(range(steps+1)):
            angle = math.radians((start_angle * (steps - t) + end_angle * t) / steps)
            x = cx + math.cos(angle) * r
            y = cy + math.sin(angle) * r
            polygon_points.append((x, y))
        
        pygame.gfxdraw.filled_polygon(arc_surf, polygon_points, line_color)
        pygame.gfxdraw.aapolygon(arc_surf, polygon_points, line_color)
        arc_surf = pygame.transform.smoothscale(arc_surf, (w, h))
        extended_field_surf.blit(arc_surf, (line_width, 0))
        arc_surf = pygame.transform.flip(arc_surf, flip_x=True, flip_y=False)
        extended_field_surf.blit(arc_surf, (line_width, 0))

        # Draw penalty box
        penalty_box_size = (
            int(p_w + 2 * line_width), 
            int(p_h + 2 * line_width)
        )

        pygame.draw.rect(extended_field_surf, line_color, (
                (0, (h - p_h) // 2 - line_width),
                penalty_box_size),
                width=line_width
            )
        pygame.draw.rect(extended_field_surf, line_color, (
                (w - p_w, (h - p_h) // 2 - line_width),
                penalty_box_size),
                width=line_width
            )
        
        # Draw middle line
        pygame.draw.rect(extended_field_surf, line_color, (
                (int((w + line_width) / 2), 0),
                (line_width, h)),
            )
        
        # Draw middle circle
        pygame.gfxdraw.filled_circle(extended_field_surf, line_width + w // 2, h // 2, 10, line_color)

        circle_surf = pygame.Surface((w, h), pygame.SRCALPHA)
        circle_surf.fill(line_color)
        circle_cut_surf = pygame.Surface((int(w * smooth_scale), int(h * smooth_scale)), pygame.SRCALPHA)
        circle_cut_surf.fill((255, 255, 255, 0))
        r = 100
        cx, cy = w // 2, h // 2
        r *= smooth_scale
        cx *= smooth_scale
        cy *= smooth_scale
        pygame.gfxdraw.filled_circle(circle_cut_surf, int(cx), int(cy), int(r), (255, 255, 255, 255))
        pygame.gfxdraw.filled_circle(circle_cut_surf, int(cx), int(cy), int(r - scaled_linewidth), (255, 255, 255, 0))
        pygame.gfxdraw.aacircle(circle_cut_surf, int(cx), int(cy), int(r), (255, 255, 255, 255))
        pygame.gfxdraw.aacircle(circle_cut_surf, int(cx), int(cy), int(r - scaled_linewidth), (255, 255, 255, 255))
        circle_cut_surf = pygame.transform.smoothscale(circle_cut_surf, (w, h))
        circle_surf.blit(circle_cut_surf, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
        extended_field_surf.blit(circle_surf, (line_width, 0))

        return extended_field_surf, (off_x - line_width, off_y)
        
    def _prerender_goals(self):
        off_x, off_y = config.FIELD_OFFSET_X, config.FIELD_OFFSET_Y
        w, h = config.FIELD_WIDTH, config.FIELD_HEIGHT
        g_w, g_h = config. GOAL_WIDTH, config.GOAL_HEIGHT
        goal_surf = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        pygame.draw.rect(goal_surf, (255, 255, 255, 100),
            ((off_x - g_w, off_y + (h - g_h) // 2), (g_w, g_h)))
        pygame.draw.rect(goal_surf, (255, 255, 255, 100),
            ((off_x + w, off_y + (h - g_h) // 2), (g_w, g_h)))
        
        return goal_surf

    def _draw_discs(self, physics: PhysicsWorld):
        off_x, off_y = config.FIELD_OFFSET_X, config.FIELD_OFFSET_Y
        font = pygame.font.SysFont(None, 16)

        for body in physics.discs_a:
            x, y = int(body.position.x), int(body.position.y)
            surf = self.disc_surfaces["a"]
            r = config.DISC_RADIUS
            self.screen.blit(surf, (off_x + x - r, off_y + y - r))
            text = f"({body.position.x:.1f}, {body.position.y:.1f})"
            if body.position.x < 0 or body.position.x > config.FIELD_WIDTH:
                surf = font.render(text, True, (180, 0, 0))
            else:
                surf = font.render(text, True, (255, 255, 255))
            rect = surf.get_rect(center=(off_x + x + config.DISC_RADIUS, off_y + y + config.DISC_RADIUS))
            self.screen.blit(surf, rect)

        for body in physics.discs_b:
            x, y = int(body.position.x), int(body.position.y)
            surf = self.disc_surfaces["b"]
            r = config.DISC_RADIUS
            self.screen.blit(surf, (off_x + x - r, off_y + y - r))
            text = f"({body.position.x:.1f}, {body.position.y:.1f})"
            if body.position.x < 0 or body.position.x > config.FIELD_WIDTH:
                surf = font.render(text, True, (180, 0, 0))
            else:
                surf = font.render(text, True, (255, 255, 255))
            rect = surf.get_rect(center=(off_x + x + config.DISC_RADIUS, off_y + y + config.DISC_RADIUS))
            self.screen.blit(surf, rect)
    
    def _draw_ball(self, physics: PhysicsWorld):
        off_x, off_y = config.FIELD_OFFSET_X, config.FIELD_OFFSET_Y
        bx, by = physics.ball.position
        x, y = int(bx), int(by)
        rotated = pygame.transform.rotate(self.ball_surface, -math.degrees(physics.ball.angle))
        rect = rotated.get_rect(center=(off_x + x, off_y + y))
        self.screen.blit(rotated, rect)

    def _draw_score(self, state: GameState):
        score = state.get_score()
        text = f"{self.team_a_abbr} {score['a']}  :  {score['b']} {self.team_b_abbr} ({state.turn_count})"
        surf = self.font.render(text, True, (255, 255, 255))
        rect = surf.get_rect(center=(self.width // 2, 20))
        self.screen.blit(surf, rect)

    def tick(self):
        self.clock.tick(config.FPS)
    
    def flip(self):
        pygame.display.flip()