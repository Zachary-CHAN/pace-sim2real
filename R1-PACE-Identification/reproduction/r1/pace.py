"""Shared offline PACE objective and parameter layout for XCBOT.

Matches leggedrobotics/pace-sim2real 7ad0f45 parameter blocks, command delay,
encoder residual and CMA distribution-mean estimate. No data generation here.
"""

import numpy as np

from .deps.cmaes import CMA
from .r1_model import BOUNDS, PARAMETERS


class ParameterSpace:
    """Convert PACE block vectors to per-joint simulator rows, without reordering joints."""

    def __init__(self, names, initial, limits, split=False):
        self.n = len(names)
        self.parameters = PARAMETERS + (["friction_ratio"] if split else [])
        self.delay_index = 4 * self.n
        self.bounds = np.vstack((np.repeat(BOUNDS[:4], self.n, axis=0), BOUNDS[4]))
        # q_start = encoder_0 + b must be physically attainable. Only training
        # data define the search box. This does not change the excitation limits.
        bias = self.bounds[3 * self.n : 4 * self.n]
        bias[:, 0] = np.maximum(bias[:, 0], limits[:, 0] - initial)
        bias[:, 1] = np.minimum(bias[:, 1], limits[:, 1] - initial)
        if np.any(bias[:, 0] >= bias[:, 1]):
            raise ValueError("Training encoders incompatible with URDF and bias bounds")
        self.order = [f"{key}/{name}" for key in PARAMETERS[:4] for name in names] + ["delay"]
        if split:
            self.bounds = np.vstack((self.bounds, np.tile([0.0, 1.0], (self.n, 1))))
            self.order.extend(f"friction_ratio/{name}" for name in names)

    def vector(self, x):
        x = np.atleast_2d(x)
        if x.shape[1] != len(self.bounds) or not np.isfinite(x).all() or np.any(abs(x) > 1 + 1e-10):
            raise ValueError("Invalid normalized candidate")
        lo, hi = self.bounds.T
        return lo + (x + 1) * 0.5 * (hi - lo)

    def unpack(self, x):
        p = self.vector(x)
        n, d = self.n, self.delay_index
        out = np.empty((len(p), n, len(self.parameters)))
        out[:, :, :4] = p[:, :d].reshape(len(p), 4, n).transpose(0, 2, 1)
        # Official PACE retains the continuous value in the checkpoint and
        # casts it to an integer when writing the nonnegative actuator delay.
        out[:, :, 4] = np.floor(p[:, d, None])
        if len(self.parameters) == 6:
            out[:, :, 5] = p[:, d + 1 :]
        return out


def pace_scores(residual):
    """One scalar per candidate. Square, sum across joints, then average over time."""
    if residual.ndim != 3 or not np.isfinite(residual).all():
        raise ValueError("Expected finite [batch, time, joint] encoder errors")
    return np.mean(np.sum(np.square(residual, dtype=float), axis=2), axis=1)


def refine(x, residuals, space, steps):
    """Optional ablation only. Damped Gauss-Newton with discrete delay replay."""
    d = space.delay_index
    unit = 2.0 / np.ptp(space.bounds[d])
    x = x.copy()

    # Keep discrete searches inside the delay bin. A reconstructed integer
    # boundary (e.g. 0.9999999999999998) would truncate to the preceding bin.
    def delay_bin(values):
        return np.minimum(1.0, (values + 0.5) * unit - 1.0)

    x[d] = delay_bin(space.unpack(x)[0, 0, 4] - space.bounds[d, 0])
    r = residuals(x)[0].ravel()
    trace = []
    for _ in range(steps):
        h = np.full(len(x), 0.005)
        h[d] = unit
        h[x > 0] *= -1
        probes = x + np.diag(h)
        jac = (residuals(probes).reshape(len(x), -1) - r).T / h
        gram = jac.T @ jac
        damping = 1e-5 * np.maximum(np.diag(gram), 1e-8)
        step = np.linalg.solve(gram + np.diag(damping), -jac.T @ r)
        trials = np.clip(x + np.array([1, 0.5, 0.25])[:, None] * step, -1, 1)
        trials[:, d] = delay_bin(np.floor((trials[:, d] + 1.0) / unit + 1e-12))
        errors = residuals(trials).reshape(len(trials), -1)
        scores = np.mean(errors**2, axis=1)
        k = int(np.argmin(scores))
        if scores[k] >= np.mean(r**2):
            break
        x, r = trials[k], errors[k]
        trace.append(float(np.sqrt(scores[k])))
        if trace[-1] < 1e-10:
            break
    return x, trace


def optimize(sim, chosen, train, space, args, progress):
    """Only the training commands, initial encoder observation and measured trace enter CMA."""
    dim = len(space.bounds)
    ids = [sim.names.index(name) for name in chosen]
    ref = train["dof_pos"][:, ids]
    initial = train["dof_pos"][0]

    def batches(x):
        x = np.atleast_2d(x)
        for start in range(0, len(x), args.batch_size):
            params = space.unpack(x[start : start + args.batch_size])
            pred = sim.simulate(chosen, params, train["applied_dof_pos"], initial=initial)
            yield pred - ref

    def residuals(x):
        return np.concatenate(list(batches(x)))

    opt = CMA(
        mean=np.zeros(dim),
        sigma=0.5,
        bounds=np.tile([-1.0, 1.0], (dim, 1)),
        population_size=args.population,
        seed=args.seed,
    )
    best_score = np.inf
    for generation in range(1, args.generations + 1):
        candidates = np.stack([opt.ask() for _ in range(args.population)])
        scores = np.concatenate([pace_scores(r) for r in batches(candidates)])
        winner = int(np.argmin(scores))
        if scores[winner] < best_score:
            best_score = float(scores[winner])
            best = candidates[winner].copy()
        opt.tell([(x, float(y)) for x, y in zip(candidates, scores)])
        spread = float((scores.max() - scores.min()) / max(scores.min(), 1e-30))
        stop = spread < args.epsilon
        progress(
            dict(
                generation=generation,
                best_rmse_rad=float(np.sqrt(best_score / len(chosen))),
                best_pace_score=best_score,
                relative_spread=spread,
            ),
            stop or generation == args.generations,
        )
        if stop:
            break

    estimate = opt.mean.copy() if args.estimator == "mean" else best
    report = dict(
        cma_generations=generation,
        early_stop=stop,
        cma_mean_vector=space.vector(opt.mean)[0].tolist(),
        cma_best_vector=space.vector(best)[0].tolist(),
        cma_best_score=best_score,
        refinement_rmse_rad=[],
    )
    if args.refine_steps:
        report["cma_rmse_rad"] = float(np.sqrt(np.mean(residuals(estimate) ** 2)))
        estimate, report["refinement_rmse_rad"] = refine(estimate, residuals, space, args.refine_steps)
    report["selected_vector"] = space.vector(estimate)[0].tolist()
    return space.unpack(estimate)[0], report
