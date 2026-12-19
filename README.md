# Triathlon Training Load & Race-Time Model

A fitness-fatigue impulse-response model with nonlinear least-squares fitting, chronological held-out 5 km runs, and Monte Carlo comparisons of 10-day and 14-day taper schedules.

![Synthetic training and taper experiment](examples/seed42/overview.svg)

## Run it

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m triathlon_model --seed 42 --races 10000 --output results
python -m unittest discover -s tests -v
```

The installed `triathlon-fit` command is equivalent. To use the example's numerical environment, choose Python 3.11+ and install `requirements-reproduce.txt` first. Windows activation: `.venv\Scripts\activate`.

## Model

Aggregate load is `(swim_minutes + bike_minutes + run_minutes) * session_rpe / 10`. Fitness and fatigue are exponentially decaying states. The state before training on day `t` predicts a timed run that day:

```text
state[t+1] = exp(-1/tau) * state[t] + load[t]
5k_seconds[t] = baseline - fitness_gain * fitness[t] + fatigue_gain * fatigue[t]
```

State starts at zero. Three bounded optimizer starts are compared using training loss only. The parameterization enforces a longer fitness decay time than fatigue decay time. The last six timed runs are held out chronologically; their times never enter fitting or the race residual pool. There is no same-day training look-ahead in the timed-run prediction.

Both taper schedules project to the **same race day**, fourteen days after the logs end. The 10-day schedule keeps four days at typical load, then ten at 45%; the 14-day schedule uses fourteen days at 45%. Typical load is the final 28-day mean. This compares the schedules as specified, not equal total training volume.

Race simulation draws centered training residuals and weather noise, scales a nominal 30-minute swim / 75-minute bike / 50-minute run, and adds stochastic transitions. Both schedules share the same random draws. The transfer from relative 5 km performance to all three sports is explicitly an illustrative assumption.

## Seed 42 synthetic demonstration

| Metric | Value |
| --- | ---: |
| Training history | 280 days / 40 weeks |
| Training / held-out timed runs | 23 / 6 |
| Held-out mean absolute percentage error | 1.93% |
| Held-out mean absolute time error | 15.65 seconds |
| Simulated races per taper | 10,000 |
| 10-day taper median finish | 150.63 minutes |
| 14-day taper median finish | 153.31 minutes |
| 10-day 90% finish interval | 146.99–154.84 minutes |
| 14-day 90% finish interval | 149.68–157.52 minutes |

The finish intervals overlap. The simulated median difference is about 2.69 minutes, conditional on fixed fitted parameters and the assumed race-transfer model. These are predictive noise intervals, not confidence intervals for a real athlete's taper benefit. Fitted parameters are poorly conditioned in this small example (Jacobian condition number about 10,763), so parameter uncertainty could change the comparison substantially. See [the report](examples/seed42/summary.json) and [run-level evaluation](examples/seed42/run_evaluation.csv).

## Use your own logs

```bash
python -m triathlon_model --training training.csv --runs timed_runs.csv --output results
```

| File | Required columns |
| --- | --- |
| Training log | `day,swim_minutes,bike_minutes,run_minutes,session_rpe` |
| Timed runs | `day,seconds_5k` |

Training must contain every day, including rest days, numbered consecutively from zero. Use RPE from 0–10. Timed-run days must be unique integer indices in the log. At least fourteen timed runs are needed for eight training points and six holdouts. Runs are assumed to precede that day's training.

The CLI saves training input, run evaluation, simulated finish times, and the JSON report. Install `matplotlib>=3.9` and run `python scripts/plot.py --results results` to regenerate charts.

## Scope

Bundled logs and run times are **synthetic**, generated from the same family of model used for fitting. Good synthetic holdout error is a software demonstration, not evidence of performance on real training histories. No Garmin, personal health data, or original resume project data are included. The model ignores injuries, weather during time trials, sport-specific adaptation, course differences, taper adherence, and uncertainty in the fitted parameters. It does not reproduce historical resume claims or provide a validated coaching prescription.

Tests verify known impulse responses, exclusion of same-day training, holdout isolation, improvement over a constant baseline on synthetic data, input validation, and simulation reproducibility.
