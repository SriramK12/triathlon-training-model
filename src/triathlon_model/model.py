"""Daily impulse-response training model with strictly chronological evaluation."""
from dataclasses import dataclass, asdict
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.signal import lfilter


@dataclass(frozen=True)
class Parameters:
    baseline: float = 1500.0  # 5 km seconds
    fitness_gain: float = 0.8
    fatigue_gain: float = 1.8
    fitness_tau: float = 42.0  # days
    fatigue_tau: float = 7.0


def response(load, tau):
    """State BEFORE each day's training: s[t+1] = exp(-1/tau)*s[t]+load[t]."""
    load = np.asarray(load, dtype=float)
    if load.ndim != 1 or not np.isfinite(load).all() or (load < 0).any() or not np.isfinite(tau) or tau <= 0:
        raise ValueError("finite nonnegative daily loads and positive tau required")
    return lfilter([1], [1, -np.exp(-1 / tau)], np.r_[0., load])[:-1]


def predict(load, parameters):
    p = parameters
    return (p.baseline - p.fitness_gain * response(load, p.fitness_tau) +
            p.fatigue_gain * response(load, p.fatigue_tau))


def training_load(log):
    columns = ["swim_minutes", "bike_minutes", "run_minutes", "session_rpe"]
    if not {"day", *columns} <= set(log.columns):
        raise ValueError(f"training CSV needs day and {columns}")
    if len(log) < 2 or not np.array_equal(log.day.to_numpy(), np.arange(len(log))):
        raise ValueError("one row per consecutive day starting at zero required; include rest days")
    values = log[columns].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any() or (log.session_rpe > 10).any():
        raise ValueError("finite nonnegative durations and RPE in [0,10] required")
    # Aggregate session-RPE load; sport-specific physiological transfer is assumed.
    return values[:, :3].sum(axis=1) * values[:, 3] / 10


def fit_model(load, timed_runs, holdout=6):
    if not {"day", "seconds_5k"} <= set(timed_runs.columns):
        raise ValueError("timed runs require day, seconds_5k")
    runs = timed_runs.sort_values("day").reset_index(drop=True)
    days = runs.day.to_numpy(dtype=float)
    observed = runs.seconds_5k.to_numpy(dtype=float)
    if (not np.isfinite(days).all() or not np.isfinite(observed).all() or
        (days != np.floor(days)).any() or (days < 0).any() or (days >= len(load)).any() or
        (observed <= 0).any() or runs.day.duplicated().any()):
        raise ValueError("unique integer days within log and positive finite run times required")
    if holdout < 1 or len(runs) - holdout < 8:
        raise ValueError("at least eight training runs and one holdout required")
    days = days.astype(int)
    split = len(runs) - holdout
    train_days, train_seconds = days[:split], observed[:split]
    # Parameterize tau_fitness=tau_fatigue+gap to preserve decay ordering.
    def unpack(x):
        return Parameters(x[0], x[1], x[2], x[3] + x[4], x[3])
    def residual(x):
        return predict(load, unpack(x))[train_days] - train_seconds
    lower, upper = [600, 0, 0, 1, 1], [3600, 5, 10, 20, 100]
    fits = [least_squares(residual, x, bounds=(lower, upper), max_nfev=2500)
            for x in [[1600, .6, 1.5, 7, 35], [1800, 1., 2., 10, 60], [1400, .4, 1., 4, 20]]]
    successful = [fit for fit in fits if fit.success and np.isfinite(fit.cost)]
    if not successful:
        raise RuntimeError("model fitting did not converge")
    fit = min(successful, key=lambda result: result.cost)
    params = unpack(fit.x)
    estimates = predict(load, params)[days]
    evaluation = runs.copy()
    evaluation["predicted_seconds"] = estimates
    evaluation["split"] = ["train"] * split + ["holdout"] * holdout
    evaluation["absolute_percentage_error"] = np.abs(estimates - observed) / observed
    report = {"parameters": asdict(params), "training_runs": split, "holdout_runs": holdout,
              "holdout_mape_percent": float(evaluation.absolute_percentage_error.iloc[split:].mean() * 100),
              "holdout_mae_seconds": float(np.abs(estimates[split:] - observed[split:]).mean()),
              "optimizer_cost": float(fit.cost), "optimizer_success": bool(fit.success),
              "jacobian_condition_number": float(np.linalg.cond(fit.jac)),
              "training_residual_std_seconds": float(np.std(observed[:split] - estimates[:split], ddof=1))}
    return params, evaluation, report


def race_simulations(load, parameters, training_residuals, races=10000, seed=42):
    """Compare 10/14-day reduced-volume schedules at the SAME future race day.

    Converts relative predicted 5 km time into an illustrative whole-race pace
    multiplier. Residuals are training-only; no parameter uncertainty is modeled.
    """
    if races < 1:
        raise ValueError("positive race count required")
    residuals = np.asarray(training_residuals, dtype=float)
    if len(residuals) < 2 or not np.isfinite(residuals).all():
        raise ValueError("at least two finite training residuals required")
    rng = np.random.default_rng(seed)
    noise = rng.choice(residuals - residuals.mean(), size=races)
    weather = rng.normal(0, .01, races)
    transition = rng.lognormal(np.log(240), .15, races)
    typical = float(np.mean(load[-28:]))
    reference = float(predict(np.r_[load, 0.], parameters)[-1])
    if reference <= 0:
        raise ValueError("model predicts a nonpositive reference time")
    results, summary = {}, {}
    for days in (10, 14):
        future = np.full(14, typical)
        future[-days:] *= .45
        extended = np.r_[load, future, 0.]
        predicted_5k = float(predict(extended, parameters)[-1])
        multiplier = (predicted_5k + noise) / reference + weather
        if (multiplier <= 0).any():
            raise ValueError("nonpositive predicted pace; inspect fitted model and residuals")
        # Nominal 1.5 km swim, 40 km bike, 10 km run: 30, 75, 50 minutes.
        seconds = (30 + 75 + 50) * 60 * multiplier + transition
        results[f"taper_{days}d_seconds"] = seconds
        summary[f"taper_{days}d"] = {"predicted_5k_seconds": predicted_5k,
                                     "median_finish_minutes": float(np.median(seconds) / 60),
                                     "finish_90pct_interval_minutes": (np.quantile(seconds, [.05, .95]) / 60).tolist()}
    summary["paired_median_10d_minus_14d_minutes"] = float(np.median(results["taper_10d_seconds"] - results["taper_14d_seconds"]) / 60)
    summary["uncertainty"] = "training residual and race noise only; fixed fitted parameters; shared noise across tapers"
    return pd.DataFrame(results), summary


def demo_data(seed=42):
    rng = np.random.default_rng(seed)
    days = np.arange(280)
    base = (50 + 20 * np.sin(days / 23) + rng.uniform(0, 40, len(days)))
    base[days % 7 == 0] = 0
    log = pd.DataFrame({"day": days, "swim_minutes": base * .2,
                        "bike_minutes": base * .5, "run_minutes": base * .3,
                        "session_rpe": rng.uniform(3, 8, len(days))})
    load = training_load(log)
    check_days = np.arange(27, 280, 9)
    times = predict(load, Parameters())[check_days] + rng.normal(0, 20, len(check_days))
    return log, pd.DataFrame({"day": check_days, "seconds_5k": times})
