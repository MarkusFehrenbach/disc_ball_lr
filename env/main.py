import sys
import pygame, pymunk

from tournament.teams import TeamGer, TeamFra
from game import Game
import config

def main():
    team_a = TeamGer()
    team_b = TeamFra()
    game = Game(team_a, team_b)
    while game.step():
        pass

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()