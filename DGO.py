import numpy as np
from test_functions import f1
from typing import Callable, Tuple, Optional
from pprint import pprint
import time


class DartsGameOptimizer:
    def __init__(self, players: int, parameters: int, iterations: int, range_value: tuple, F: Callable, time_budget:float=40, seed=None):
        self.iterations = iterations
        self.players = players
        self.parameters = parameters
        self.range_value = range_value
        self.F = F
        self.F_vector = np.empty(players)
        self.ratings = np.empty(players)
        self.probabilities = np.empty(players)
        self.chance = np.empty(players)
        self.S = np.empty(82)
        self.SC_i = np.empty(players, dtype=object)
        self.s_norms = np.empty(players)
        self.set_S()
        self.population = np.random.uniform(low=range_value[0], high=range_value[1], size=(players, parameters))
        self.rng = np.random.default_rng(seed=seed)
        # print(self.parameters)
        self._t0 = None
        self.time_budget = time_budget

    def _start_timer(self,):
        if self._t0 is None:
            self._t0 = time.time()

    def _time_exceeded(self,):
        return (self.time_budget is not None) and (time.time() - self._t0 >= self.time_budget)

    def rate(self,):
        self.best_i = np.argmin(self.F_vector)
        self.worst_i = np.argmax(self.F_vector)
        self.best = np.min(self.F_vector)
        self.worst = np.max(self.F_vector)
        self.best_args = self.population[self.best_i].copy()
        self.worst_args = self.population[self.worst_i].copy()

    def set_ratings(self,):

        w = self.worst - self.F_vector
        S = w.sum()
        if S == 0.0:
            N = self.players
            self.ratings = np.full(N, 1.0 / N)
            self.probabilities = np.ones(N)
            return
        numerator = self.F_vector - self.worst
        denominator = np.sum(self.F_vector - self.worst) # число (float)
        # pprint(numerator)
        # pprint(denominator)
        self.ratings = numerator / denominator
        # self.ratings = w / S
        # pprint(self.ratings)
        
        self.probabilities = self.ratings / self.ratings.max()
        # self.probabilities = np.clip(self.probabilities, 0.0, 1.0)
        # print(np.max(self.ratings))
        pprint(self.probabilities)

    def set_S(self,):
        singles = np.concatenate([np.arange(1, 21), np.arange(1, 21)])
        doubles = 2 * np.arange(1, 21)
        triples = 3 * np.arange(1, 21)
        bulls = np.array([25, 50])
        self.S = np.concatenate([singles, doubles, triples, bulls])
        self.S = np.sort(self.S)[::-1]

    def calculate_C_and_SC_i_and_s_norms(self,):
        self.chance = np.round(82 * (1 - self.probabilities)).astype(int)
        # print("HELLO", self.chance)
        self.chance = np.clip(self.chance, 1, len(self.S) - 1)

        for i, (p, c) in enumerate(zip(self.probabilities, self.chance)):
            seg = self.S[:c] if self.rng.random() < p else self.S[c:]
            self.SC_i[i] = seg
            throws = self.rng.choice(seg, size=3, replace=True)
            self.s_norms[i] = float(throws.sum()) / 180.0

        # print(self.SC_i)

    def update_population(self):
        # print(self.parameters, "_____________")
        r = self.rng.random(size=(self.players, self.parameters))
        # print(r)
        s_expanded = self.s_norms[:, None]
        self.population = self.population + r * (self.best_args[None, :] - 3.0 * s_expanded * self.population)
    
    def solve_F(self):
        for i, player in enumerate(self.population):
            self.F_vector[i] = self.F(player)


    def run(self,):
        self._start_timer()

        for i in range(self.iterations):
            if self._time_exceeded():
                return {"iter": i, "best": self.best, "population_best": self.best_args}
            self.solve_F()
            self.rate()
            self.set_ratings()
            self.calculate_C_and_SC_i_and_s_norms()
            self.update_population()
            print(self.best, self.best_args)
        
        return {"iter": i, "best": self.best, "population_best": self.best_args}
