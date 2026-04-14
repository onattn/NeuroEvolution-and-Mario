import pygame as pg
import numpy as np
import random
import sys
import pickle
import os

from data import constants as c
from data.states.level1 import Level1

# CONFIG
POP_SIZE = 30
GENERATIONS = 1000
STEPS_PER_IND = 2500 
SAVE_FILE = "best_mario.pkl"

class NN:
    def __init__(self):
        self.w1 = np.random.standard_normal((11, 32)) 
        self.w2 = np.random.standard_normal((32, 3))

    def forward(self, x):
        x = np.tanh(np.dot(x, self.w1))
        return np.dot(x, self.w2)

class Individual:
    def __init__(self):
        self.brain = NN()
        self.fitness = -1e10
        self.max_x = 0

def get_state(mario, level, max_x):
    enemy_d = 1.0
    for e in level.enemy_group:
        d = (e.rect.x - mario.rect.x) / 800.0
        if 0 < d < enemy_d: enemy_d = d

    pipe_d, pipe_h = 1.0, 0.0
    for p in level.ground_step_pipe_group:
        d = (p.rect.x - mario.rect.x) / 800.0
        if 0 < d < pipe_d: 
            pipe_d = d
            pipe_h = (mario.rect.y - p.rect.y) / 100.0

    pw_d = 1.0
    for pw in level.powerup_group:
        d = (pw.rect.x - mario.rect.x) / 800.0
        if 0 < d < pw_d: pw_d = d

    return np.array([
        mario.x_vel / 6.0, 
        mario.y_vel / 15.0, 
        mario.rect.y / 600.0,
        enemy_d, pipe_d, pipe_h, pw_d,
        1.0 if mario.state in ['jump', 'fall'] else 0.0,
        1.0 if mario.big else 0.0,
        (max_x - mario.rect.x) / 100.0, 
        1.0 
    ])

def evolve(population, global_best):
    population.sort(key=lambda x: x.fitness, reverse=True)
    new_pop = [pickle.loads(pickle.dumps(global_best))]
    
    power = 0.5

    while len(new_pop) < POP_SIZE:
        if len(new_pop) < 12: 
            child = pickle.loads(pickle.dumps(global_best))
        elif len(new_pop) < 22:
            p1, p2 = random.sample(population[:10], 2)
            child = Individual()
            mask = np.random.rand(*child.brain.w1.shape) > 0.5
            child.brain.w1 = np.where(mask, p1.brain.w1, p2.brain.w1)
        else:
            child = Individual()
            power = 0
            
        if power > 0:
            child.brain.w1 += np.random.normal(0, power, child.brain.w1.shape)
            child.brain.w2 += np.random.normal(0, power, child.brain.w2.shape)
        new_pop.append(child)
    return new_pop

def run_mario(ind, ind_index, screen, clock, mode="train"):
    level = Level1()
    persist = {c.LEVEL_STATE: c.NOT_FROZEN, c.MARIO_DEAD: False, c.SCORE: 0, 
               c.COIN_TOTAL: 0, c.LIVES: 1, c.CURRENT_TIME: 0.0, 
               c.CAMERA_START_X: 0, c.TOP_SCORE: 0}
    level.startup(0.0, persist)
    mario = level.mario
    
    curr_max_x, stuck, total_v = 0, 0, 0
    got_big = False

    for step in range(STEPS_PER_IND):
        pg.event.pump() 
        state = get_state(mario, level, curr_max_x)
        out = ind.brain.forward(state)
        
        go_right = out[0] > 0
        run_boost = out[0] > 0.6
        do_jump = out[1] > -0.2 
        
        keys = {pg.K_RIGHT: go_right, pg.K_a: do_jump, 
                pg.K_LEFT: out[2] > 0.98, pg.K_s: run_boost, pg.K_DOWN: False}

        level.update(screen, keys, step * 16.67)
        total_v += max(0, mario.x_vel)

        if mario.rect.x > curr_max_x:
            curr_max_x, stuck = mario.rect.x, 0
        else:
            stuck += 1

        if mario.big: got_big = True

        if mode == "replay" or (mode == "train" and ind_index == 0):
            if step % 2 == 0:
                level.blit_everything(screen)
                pg.display.update()
                if mode == "replay": clock.tick(60)

        if mario.dead or stuck > 200 or (curr_max_x - mario.rect.x) > 50:
            break
            
    dist_reward = curr_max_x * 2.0
    avg_vel = (total_v / (step + 1))
    coin_reward = level.persist[c.COIN_TOTAL] * 60.0
    score_reward = level.persist[c.SCORE] * 0.3
    powerup_bonus = 600 if got_big else 0 
    
    ind.max_x = curr_max_x
    ind.fitness = dist_reward + (avg_vel * 15) + coin_reward + score_reward + powerup_bonus - (step * 0.1)
    return ind.fitness

def main():
    pg.init()
    screen = pg.display.set_mode((c.SCREEN_WIDTH, c.SCREEN_HEIGHT))
    clock = pg.time.Clock()

    print("[t] Train, [r] Replay, [n] New Start")
    choice = input(">> ").lower()
    
    if choice == 'n' and os.path.exists(SAVE_FILE):
        os.remove(SAVE_FILE)
        choice = 't'

    global_best_ind = None
    if os.path.exists(SAVE_FILE):
        with open(SAVE_FILE, 'rb') as f:
            global_best_ind = pickle.load(f)

    if choice == 'r':
        if global_best_ind:
            run_mario(global_best_ind, 0, screen, clock, mode="replay")
        else: print("No save file")
    else:
        population = [Individual() for _ in range(POP_SIZE)]
        
        if global_best_ind:
            population[0] = global_best_ind
        else:
            global_best_ind = population[0]

        for gen in range(GENERATIONS):
            for i, ind in enumerate(population):
                run_mario(ind, i, screen, clock, mode="train")
            
            population.sort(key=lambda x: x.fitness, reverse=True)
            
            gen_best = population[0]
            if gen_best.max_x > global_best_ind.max_x or (gen_best.max_x == global_best_ind.max_x and gen_best.fitness > global_best_ind.fitness):
                global_best_ind = pickle.loads(pickle.dumps(gen_best))
                with open(SAVE_FILE, 'wb') as f:
                    pickle.dump(global_best_ind, f)
                print(f"GEN {gen} | NEW RECORD: {int(global_best_ind.max_x)} | Fit: {int(global_best_ind.fitness)}")
            else:
                print(f"GEN {gen} | Global Best X: {int(global_best_ind.max_x)}")

            population = evolve(population, global_best_ind)

if __name__ == "__main__":
    main()