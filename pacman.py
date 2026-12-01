#!/usr/bin/env python3
"""Playable clean-room Pac-Man. Run:  python3 pacman.py
Keys: Arrows / WASD move, P pause, Q (or Esc) quit, R reset to a fresh game,
      A toggle the search AI player, L toggle the RL (PPO) player,
      T toggle ghost-target debug overlay,
      - / + slower / faster (live speed adjust).
All art is drawn with pygame primitives -- no ripped sprites or sounds.
"""
import sys
import pygame
from pacman.engine import (Game, MAZE, W, H, UP, LEFT, DOWN, RIGHT,
                           HOUSE_TILES, DOOR_TILES, TUNNEL_ROW)
from pacman.agents import SearchAgent

TILE = 24
WIDTH, HEIGHT = W * TILE, H * TILE + 48
KEYMAP = {pygame.K_UP: UP, pygame.K_w: UP, pygame.K_DOWN: DOWN, pygame.K_s: DOWN,
          pygame.K_LEFT: LEFT, pygame.K_a: LEFT, pygame.K_RIGHT: RIGHT, pygame.K_d: RIGHT}
GHOST_BODY = {"blinky": (235, 50, 40), "pinky": (245, 150, 200),
              "inky": (60, 210, 245), "clyde": (245, 165, 60)}


def draw(screen, game, font, show_targets, ai_label=None, paused=False):
    screen.fill((0, 0, 10))
    for y, row in enumerate(MAZE):
        for x, ch in enumerate(row):
            cx, cy = x * TILE, y * TILE
            if ch == "#":
                pygame.draw.rect(screen, (25, 25, 190), (cx + 1, cy + 1, TILE - 2, TILE - 2), 2, border_radius=5)
            elif (x, y) in DOOR_TILES:
                pygame.draw.rect(screen, (240, 170, 200), (cx, cy + TILE // 2 - 2, TILE, 4))
            if (x, y) in game.dots:
                pygame.draw.circle(screen, (250, 200, 160), (cx + TILE // 2, cy + TILE // 2), 3)
            if (x, y) in game.powers:
                r = 8 if (pygame.time.get_ticks() // 250) % 2 else 6
                pygame.draw.circle(screen, (250, 200, 160), (cx + TILE // 2, cy + TILE // 2), r)
    if game.fruit_active:
        fx, fy = game.fruit_tile[0] * TILE + TILE // 2, game.fruit_tile[1] * TILE + TILE // 2
        pygame.draw.circle(screen, (230, 30, 40), (fx, fy), 8)
        pygame.draw.rect(screen, (60, 180, 60), (fx, fy - 12, 3, 6))
    # Pac-Man (wedge, mouth animates; closed while paused by dot-pause is fine)
    px, py = int(game.pac_x * TILE + TILE // 2), int(game.pac_y * TILE + TILE // 2)
    mouth = 35 if (pygame.time.get_ticks() // 120) % 2 else 8
    ang = {RIGHT: 0, DOWN: 90, LEFT: 180, UP: 270}[game.pac_dir]
    pygame.draw.circle(screen, (245, 225, 0), (px, py), TILE // 2 - 1)
    wedge = [(px, py)]
    for a in range(ang - mouth, ang + mouth + 1, 10):
        import math
        r = math.radians(a)
        wedge.append((px + int(14 * math.cos(r)), py + int(14 * math.sin(r))))
    pygame.draw.polygon(screen, (0, 0, 10), wedge)
    # Ghosts
    for g in game.ghosts:
        gx, gy = int(g.x * TILE + TILE // 2), int(g.y * TILE + TILE // 2)
        if g.state == "eyes" or g.state == "entering":
            body = None
        elif game.frightened:
            flash = game.fright_clock < 2 and (pygame.time.get_ticks() // 200) % 2
            body = (240, 240, 240) if flash else (35, 35, 200)
        else:
            body = GHOST_BODY[g.name]
        if body:
            pygame.draw.rect(screen, body, (gx - 10, gy - 4, 20, 14), border_radius=4)
            pygame.draw.circle(screen, body, (gx, gy - 4), 10)
            for fx in (-7, 0, 7):
                pygame.draw.circle(screen, body, (gx + fx, gy + 10), 3)
        # eyes look along travel direction
        for ex in (-5, 5):
            exx, eyy = gx + ex + g.direction[0] * 2, gy - 4 + g.direction[1] * 2
            pygame.draw.circle(screen, (255, 255, 255), (exx, eyy), 4)
            pygame.draw.circle(screen, (30, 30, 220), (exx + g.direction[0] * 2, eyy + g.direction[1] * 2), 2)
        if show_targets and g.state == "active":
            tx, ty = game.ghost_target(g)
            pygame.draw.rect(screen, GHOST_BODY[g.name], (tx * TILE + 6, ty * TILE + 6, TILE - 12, TILE - 12), 2)
            pygame.draw.line(screen, GHOST_BODY[g.name], (gx, gy), (tx * TILE + TILE // 2, ty * TILE + TILE // 2), 1)
    # HUD
    hud = font.render(f"SCORE {game.score}   LIVES {game.lives}   LEVEL {game.level}   SPEED {game.speed_scale:g}x   "
                      f"MODE {'FRIGHT ' + format(game.fright_clock, '.0f') if game.frightened else game.mode.upper()}", True, (240, 240, 240))
    screen.blit(hud, (8, H * TILE + 10))
    if game.ready_clock > 0:
        t = font.render("READY!", True, (245, 225, 0))
        screen.blit(t, (WIDTH // 2 - 30, 17 * TILE))
    if ai_label:
        t = font.render(ai_label, True, (120, 255, 160))
        screen.blit(t, (WIDTH // 2 - 170, 15 * TILE))
    if paused:
        t = font.render("PAUSED - P to resume", True, (240, 240, 240))
        screen.blit(t, (WIDTH // 2 - 95, 17 * TILE))
    if game.game_over:
        t = font.render("GAME OVER - press R", True, (255, 80, 60))
        screen.blit(t, (WIDTH // 2 - 90, 17 * TILE))
    if game.level_clear:
        t = font.render("LEVEL CLEAR - press R for next level", True, (120, 255, 120))
        screen.blit(t, (WIDTH // 2 - 150, 17 * TILE))


def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Pac-Man - clean-room build (faithful ghost AI)")
    font = pygame.font.SysFont("dejavusans", 18)
    clock = pygame.time.Clock()
    game = Game()
    agent = SearchAgent()
    rl_agent = None
    show_targets, paused, ai_on, rl_on = False, False, False, False
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                pygame.quit(); sys.exit()
            if e.type == pygame.KEYDOWN:
                if e.key in (pygame.K_ESCAPE, pygame.K_q):
                    pygame.quit(); sys.exit()
                if e.key in KEYMAP:
                    game.pac_want = KEYMAP[e.key]
                    ai_on = False
                    rl_on = False
                elif e.key == pygame.K_p:
                    paused = not paused
                elif e.key == pygame.K_t:
                    show_targets = not show_targets
                elif e.key == pygame.K_a:
                    ai_on = not ai_on
                    if ai_on:
                        rl_on = False
                elif e.key == pygame.K_l:
                    if rl_on:
                        rl_on = False
                    else:
                        try:
                            if rl_agent is None:
                                from pacman.rl_agent import RLAgent
                                rl_agent = RLAgent()
                            rl_on, ai_on = True, False
                            print(f"RL player ON (model: {rl_agent.path})")
                        except Exception as ex:
                            print(f"RL player unavailable: {ex}")
                elif e.key == pygame.K_MINUS:
                    game.speed_scale = max(0.2, round(game.speed_scale - 0.05, 2))
                elif e.key in (pygame.K_EQUALS, pygame.K_PLUS):
                    game.speed_scale = min(1.5, round(game.speed_scale + 0.05, 2))
                elif e.key == pygame.K_r:
                    if game.level_clear and not game.game_over:
                        lvl, sc, lv = game.level + 1, game.score, game.lives
                        keep_speed = game.speed_scale
                        game = Game(); game.level, game.score, game.lives = lvl, sc, lv
                        game.speed_scale = keep_speed
                        game._load_dots(); game.reset_positions()
                    else:
                        keep_speed = game.speed_scale
                        game = Game(); game.speed_scale = keep_speed
        if not paused:
            if not game.game_over and not game.level_clear:
                if rl_on and rl_agent is not None:
                    game.pac_want = rl_agent.decide(game)
                elif ai_on:
                    game.pac_want = agent.decide(game)
            game.step(min(clock.get_time() / 1000.0, 0.05))
        else:
            clock.tick()
        label = None
        if rl_on:
            label = "RL (PPO) PLAYING - L or any arrow key to take over"
        elif ai_on:
            label = "SEARCH AI PLAYING - A or any arrow key to take over"
        draw(screen, game, font, show_targets, label, paused)
        pygame.display.flip()
        clock.tick(60)


if __name__ == "__main__":
    main()
