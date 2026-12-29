"""Shared motor command delay search for ideal and rigid-link transmissions."""

import itertools

import numpy as np

from ..deps.cmaes import CMA


def search_delays(
    sim,
    train,
    *,
    independent,
    generations,
    population,
    seed,
    max_delay_ms=25.0,
    initial_delay_ms=None,
    mode="integer",
):
    """Score the training motors only. No validation observations enter the search."""
    if generations < 1 or population < 4 or not np.isfinite(max_delay_ms) or max_delay_ms <= 0:
        raise ValueError("Invalid optimizer settings")
    dt_ms = sim.sample_dt * 1000
    if mode == "integer" and not np.isclose(max_delay_ms / dt_ms, round(max_delay_ms / dt_ms)):
        raise ValueError("max delay must be a whole number of steps")
    initial = 0.0 if initial_delay_ms is None else float(initial_delay_ms)
    if not 0 <= initial <= max_delay_ms:
        raise ValueError("Initial delay outside bounds")
    n = 2 if independent else 1
    cache = {}
    history = []

    def physical(x):
        v = (np.asarray(x) + 1) * max_delay_ms / 2
        if mode == "integer":
            v = np.floor(v / dt_ms + 0.5) * dt_ms
        return np.repeat(v, 2) if n == 1 else v

    def evaluate(delays):
        delays = np.atleast_2d(delays)
        keys = [tuple(float(v) for v in d) for d in delays]
        missing = list(dict.fromkeys(k for k in keys if k not in cache))
        # 每批最多8个候选，避免一次保存太多全机器人状态。
        for start in range(0, len(missing), 8):
            group = missing[start : start + 8]
            _, motors = sim.predict(train, np.array(group), mode)
            scores = np.mean((motors - train["motor_position_rad"]) ** 2, axis=(1, 2))
            if not np.isfinite(scores).all():
                raise FloatingPointError("Invalid trajectory in motor delay search")
            for key, score in zip(group, scores):
                cache[key] = float(score)
        return np.array([cache[k] for k in keys])

    initial_pair = np.array([initial, initial])
    evaluate(initial_pair)
    opt = CMA(
        mean=np.zeros(n) if initial_delay_ms is None else np.full(n, 2 * initial / max_delay_ms - 1),
        sigma=0.5,
        bounds=np.tile([-1.0, 1.0], (n, 1)),
        population_size=population,
        seed=seed,
    )
    for generation in range(generations):
        xs = [opt.ask() for _ in range(population)]
        params = np.array([physical(x) for x in xs])
        scores = evaluate(params)
        opt.tell([(x, float(s)) for x, s in zip(xs, scores)])
        best_key = min(cache, key=cache.get)
        history.append(
            dict(
                generation=generation + 1,
                best_delay_ms=best_key,
                motor_rmse_rad=float(np.sqrt(cache[best_key])),
            )
        )
    cma_best = min(cache, key=cache.get)
    # 离散范围小，完整扫描用来检验CMA是否漏掉更优的毫秒数，不利用真值。
    if mode == "integer":
        grid = np.arange(round(max_delay_ms / dt_ms) + 1) * dt_ms
        candidates = (
            np.array(list(itertools.product(grid, repeat=2)))
            if independent
            else np.column_stack((grid, grid))
        )
        evaluate(candidates)
    best = min(cache, key=cache.get)
    best = np.asarray(best)
    return best, initial_pair, cma_best, cache, history
