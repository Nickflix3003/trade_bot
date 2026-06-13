"""A genetic algorithm over strategy parameters — "breed the best bots".

A genome is a parameter dict. Fitness is supplied by the caller (typically the
mean out-of-sample / cross-market excess return, so evolution optimises for
*robustness* rather than a single lucky fit). Selection is tournament-based;
crossover is uniform over genes; mutation resamples a gene from its allowed set.

Genetic search shines when the parameter space is large or rugged enough that a
full grid is wasteful — it spends evaluations where the fitness is climbing.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass, field

from ..strategies import build_strategy
from ..strategies.base import Strategy
from .search import STRATEGY_SPACES, build_safe

Genome = dict


@dataclass
class EvolutionResult:
    strategy: str
    best_genome: Genome
    best_fitness: float
    history: list[float] = field(default_factory=list)  # best fitness per generation
    evaluations: int = 0

    def build(self) -> Strategy:
        return build_strategy(self.strategy, **self.best_genome)


def _random_genome(space, rng) -> Genome:
    return {k: rng.choice(v) for k, v in space.items()}


def _crossover(a: Genome, b: Genome, rng) -> Genome:
    return {k: (a[k] if rng.random() < 0.5 else b[k]) for k in a}


def _mutate(g: Genome, space, rng, rate: float) -> Genome:
    out = dict(g)
    for k in out:
        if rng.random() < rate:
            out[k] = rng.choice(space[k])
    return out


def _tournament_select(pop, fitnesses, rng, k=3):
    best_i = None
    for _ in range(k):
        i = rng.randrange(len(pop))
        if best_i is None or fitnesses[i] > fitnesses[best_i]:
            best_i = i
    return pop[best_i]


def evolve(
    strategy: str,
    fitness_fn: Callable[[Genome], float],
    *,
    space: dict | None = None,
    population: int = 24,
    generations: int = 12,
    mutation_rate: float = 0.2,
    elitism: int = 2,
    seed: int = 0,
) -> EvolutionResult:
    """Evolve a strategy's parameters to maximise ``fitness_fn(genome)``."""
    space = space or STRATEGY_SPACES[strategy]
    rng = random.Random(seed)

    def valid(g):
        return build_safe(strategy, g) is not None

    # seed an initial valid population
    pop: list[Genome] = []
    guard = 0
    while len(pop) < population and guard < population * 50:
        guard += 1
        g = _random_genome(space, rng)
        if valid(g):
            pop.append(g)
    if not pop:
        raise ValueError(f"could not build any valid genome for {strategy!r}")

    cache: dict[tuple, float] = {}
    evals = 0

    def fitness(g):
        nonlocal evals
        key = tuple(sorted(g.items(), key=lambda kv: kv[0]))
        if key not in cache:
            cache[key] = fitness_fn(g)
            evals += 1
        return cache[key]

    history: list[float] = []
    best_genome, best_fit = None, float("-inf")

    for _ in range(generations):
        fits = [fitness(g) for g in pop]
        ranked = sorted(zip(pop, fits), key=lambda t: t[1], reverse=True)
        if ranked[0][1] > best_fit:
            best_genome, best_fit = dict(ranked[0][0]), ranked[0][1]
        history.append(ranked[0][1])

        nxt: list[Genome] = [dict(g) for g, _ in ranked[:elitism]]  # elitism
        guard = 0
        while len(nxt) < population and guard < population * 50:
            guard += 1
            pa = _tournament_select(pop, fits, rng)
            pb = _tournament_select(pop, fits, rng)
            child = _mutate(_crossover(pa, pb, rng), space, rng, mutation_rate)
            if valid(child):
                nxt.append(child)
        # If breeding kept producing invalid children (e.g. a converged population),
        # top up from the current elites rather than spinning forever.
        i = 0
        while len(nxt) < population:
            nxt.append(dict(ranked[i % len(ranked)][0]))
            i += 1
        pop = nxt

    return EvolutionResult(strategy, best_genome, best_fit, history, evals)
