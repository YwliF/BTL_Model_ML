"""Allocate training to qualified models, lock a temporal stack, then audit and export."""

import argparse
from dataclasses import asdict, replace
from functools import lru_cache
from itertools import product
import json
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from src.demand_v25 import HORIZON, ROOT
from src.tournament_v25 import (
    CONFIGS, DEVELOPMENT, DIAGNOSTIC, DIR, HOLDOUT, OLD_CANDIDATE, PILOT, Config,
    Tournament, digest, json_write, local_optional_packages, rmsle, save_checkpoint,
)


V15 = "v15_archive"
MODES = ("global", "horizon", "activity_promo", "family", "family_activity", "cluster")
QUALIFY = ("2016-07-30", "2016-09-16", "2017-03-12", "2017-05-15")
TUNING = ("2016-08-31", "2017-02-24", "2017-04-29")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def strengths(tournament, date, x, cap):
    base = tournament.reference.get(date, x[:, 0])
    residual = (x[:, 0] - base).clip(-cap, cap)
    promo_gap = (x[:, 23] / 2).clip(-1, 1)
    drift = ((x[:, 17] - x[:, 19]) * .65).clip(-1, 1)
    sparse = (x[:, 1] < .85) * (x[:, 1] - .5)
    return base, np.column_stack([residual, np.ones(len(x)), promo_gap, drift, sparse])


def groups(x, mode):
    h = ((x[:, 5] - 1) // 4).astype(int)
    family, cluster = x[:, 7].astype(int), x[:, 8].astype(int)
    activity = np.digitize(x[:, 1], [.23, .68, .94])
    if mode == "horizon":
        return h, 4
    if mode == "activity_promo":
        return 2 * activity + (x[:, 4] > 0), 8
    if mode == "family":
        return family, 33
    if mode == "family_activity":
        return 2 * family + (activity >= 2), 66
    if mode == "cluster":
        return cluster, int(cluster.max()) + 1
    return np.zeros(len(x), dtype=int), 1


def rank(tournament, candidates, dates):
    results = []
    for name, predictors in candidates.items():
        predictions = [np.mean([tournament.fit(date, key, cfg) for key, cfg in predictors], axis=0)
                       for date in dates]
        window = {date: rmsle(tournament.actual(date), pred) for date, pred in zip(dates, predictions)}
        blend = {date: rmsle(tournament.actual(date), .75*tournament.reference[date]+.25*pred)
                 for date, pred in zip(dates, predictions) if date in tournament.reference}
        result = dict(name=name, folds=window, rmsle=float(np.sqrt(np.mean(np.square(list(window.values()))))),
                      blend_folds=blend, blend_rmsle=float(np.sqrt(np.mean(np.square(list(blend.values()))))) if blend else None)
        results.append(result)
    return sorted(results, key=lambda r: (r["blend_rmsle"] if r["blend_rmsle"] is not None else r["rmsle"]))


def qualify(tournament):
    path = DIR / "screening.json"
    if not path.exists():
        raise FileNotFoundError("Run src.tournament_v25 screen before qualification")
    screening = read(path)
    initial = [name for name in screening["ranking"] if name in CONFIGS]
    if len(initial) < 3:
        raise ValueError("Need at least three completed screening candidates")
    first = rank(tournament, {k: [(k, CONFIGS[k])] for k in initial}, QUALIFY[:2])
    advancing = [r["name"] for r in first[:7]]
    second = rank(tournament, {k: [(k, CONFIGS[k])] for k in advancing}, QUALIFY)
    selected = [r["name"] for r in second[:5]]
    top = second[0]["name"]
    # Preserve the tuned model family and diverse alternatives for the stack.
    report = dict(round1=first, round2=second, selected=selected, tuning_family=top)
    json_write(DIR / "qualification.json", report)
    print("Qualifying models", [(r["name"], round(r["rmsle"], 6)) for r in second], flush=True)
    return report


def advanced(tournament, trials):
    if trials < 1:
        raise ValueError("Use at least one tuning trial")
    path = DIR / "qualification.json"
    qualification = read(path) if path.exists() else qualify(tournament)
    parent = CONFIGS[qualification["tuning_family"]]
    study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=705),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=0),
        storage=f"sqlite:///{DIR / 'trials.sqlite3'}",
        study_name=f"retail-{tournament.version}-{parent.method}", load_if_exists=True,
    )

    def objective(trial):
        method = parent.method
        leaves = trial.suggest_int("leaves", 5, 8) if method in ("cat", "xgb") else trial.suggest_int("leaves", 23, 71, step=8)
        if method in ("ridge", "tweedie", "extra"):
            leaves = parent.leaves
        cfg = replace(parent,
                      window=trial.suggest_categorical("window", [0, 550, 820]),
                      half_life=trial.suggest_categorical("half_life", [115, 220, 430, 680]),
                      months=trial.suggest_categorical("months", [0., .45, 1.5, 3.]),
                      budget=trial.suggest_categorical("budget", [120_000, 175_000, 225_000]),
                      rounds=trial.suggest_int("rounds", 125, 325, step=25) if method != "extra" else 65,
                      leaves=leaves, core=trial.suggest_categorical("core", [False, True]))
        trial.set_user_attr("config", asdict(cfg))
        values = []
        for i, date in enumerate(TUNING):
            p = tournament.fit(date, "advanced", cfg)
            old = tournament.reference.get(date)
            values.append(rmsle(tournament.actual(date), p if old is None else .70*old+.30*p))
            trial.report(float(np.sqrt(np.mean(np.square(values)))), i)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.sqrt(np.mean(np.square(values))))

    done = sum(t.state.is_finished() for t in study.trials)
    study.optimize(objective, n_trials=max(0, trials-done))
    rows = [dict(number=t.number, state=t.state.name, value=t.value, **t.user_attrs) for t in study.trials]
    complete = sorted([r for r in rows if r["state"] == "COMPLETE"], key=lambda r: r["value"])
    promoted = {f"advanced_{r['number']}": [(f"advanced", Config(**r["config"]))] for r in complete[:4]}
    promoted.update({name: [(name, CONFIGS[name])] for name in qualification["selected"][:3]})
    review = rank(tournament, promoted, QUALIFY)
    best = review[0]["name"]
    op = promoted[best][0][1]
    if op.method not in ("ridge", "tweedie"):
        promoted["elite_seed_mean"] = [(promoted[best][0][0], op),
                                      ("elite", replace(op, seed=1973)), ("elite", replace(op, seed=2819))]
        elite = rank(tournament, {"elite_seed_mean": promoted["elite_seed_mean"]}, QUALIFY)
        review = sorted(review + elite, key=lambda r: (r["blend_rmsle"] or r["rmsle"]))
    finalists = list(dict.fromkeys([r["name"] for r in review[:3]] + qualification["selected"][:3]))
    plans = {name: [dict(name=k, config=asdict(cfg)) for k, cfg in promoted.get(name, [(name, CONFIGS.get(name))])]
             for name in finalists}
    json_write(DIR / "advanced.json", dict(study=study.study_name, trials=rows, ranking=review, finalists=plans))
    print("Finalists", finalists, flush=True)
    return plans


class Stack:
    def __init__(self, tournament, plans):
        self.tournament = tournament
        self.plans = plans
        self.names = tuple(plans)

    @lru_cache(maxsize=23)
    def fold(self, date):
        t = self.tournament
        x = t.data.features(t.dates[date], t.rows)
        candidate = {name: np.mean([t.fit(date, arm["name"], Config(**arm["config"])) for arm in arms], axis=0)
                     for name, arms in self.plans.items()}
        return x, t.actual(date), candidate

    def design(self, date, cap, bias):
        x, y, candidate = self.fold(date)
        base, extra = strengths(self.tournament, date, x, cap)
        parts = [(candidate[n] - base).clip(-cap, cap) for n in self.names]
        parts.append(extra[:, 0])
        if bias:
            parts += [extra[:, j] for j in range(1, extra.shape[1])]
        return x, y, base, np.column_stack(parts).astype(np.float64)

    @lru_cache(maxsize=1100)
    def cross_products(self, date, mode, cap, bias):
        x, actual, base, design = self.design(date, cap, bias)
        tag, total = groups(x, mode)
        valid = np.isfinite(actual)
        grams, rhs, count = [], [], []
        for group in range(total):
            keep = valid & (tag == group)
            xs = design[keep]
            grams.append(xs.T @ xs)
            rhs.append(xs.T @ (actual[keep] - base[keep]).clip(-2.4, 2.4))
            count.append(keep.sum())
        return np.asarray(grams), np.asarray(rhs), np.asarray(count)

    def train(self, date, config, training=DEVELOPMENT):
        mode, cap, bias = config["mode"], config["cap"], config["bias"]
        cut = self.tournament.dates[date]
        prior = [d for d in training if self.tournament.dates[d] + HORIZON <= cut]
        n_models = len(self.names) + 1
        n_coefficients = n_models + (4 if bias else 0)
        groups_count = groups(self.fold(date)[0], mode)[1]
        if not prior:
            return np.zeros((groups_count, n_coefficients))
        ages = (cut - np.asarray([self.tournament.dates[d] for d in prior], dtype=float))
        time_weights = np.exp2(-ages / config["half_life"]) * (
            1 + config["season"] * np.maximum(0., np.cos(ages*2*np.pi/365.25))**3)
        gram, rhs, n = [np.tensordot(time_weights, blocks, axes=1) for blocks in
                        zip(*[self.cross_products(d, mode, cap, bias) for d in prior])]
        limit = config["limit"]
        penalty = config["penalty"]
        common = solve(gram.sum(axis=0), rhs.sum(axis=0), n.sum(), np.zeros(n_coefficients),
                       penalty, n_models, limit)
        if groups_count == 1:
            return common[None]
        return np.asarray([solve(g, r, size, common, penalty*config["shrink"], n_models, limit)
                           for g, r, size in zip(gram, rhs, n)])

    def forecast(self, date, config, training=DEVELOPMENT, weights=None):
        x, _, base, design = self.design(date, config["cap"], config["bias"])
        if weights is None:
            weights = self.train(date, config, training)
        tag, _ = groups(x, config["mode"])
        return (base + np.sum(design * weights[tag], axis=1)).clip(0)


def solve(gram, rhs, n, center, penalty, count, limit):
    if n == 0:
        return center
    gram = gram / n
    rhs = rhs / n
    reg = np.ones(len(center)) * penalty
    reg[count:] = max(.10, penalty * 8)
    reg[-4:] *= 1.6 if len(center) > count else 1.
    system = gram + np.diag(reg)
    objective = rhs + reg * center
    result = minimize(lambda w: .5*w @ system @ w - objective @ w, center,
                      jac=lambda w: system @ w - objective, method="SLSQP",
                      bounds=[(0., limit)] * count + [(-.09, .09)] * (len(center)-count),
                      constraints=[{"type": "ineq", "fun": lambda w: limit - w[:count].sum()}],
                      options={"maxiter": 70, "ftol": 1e-11})
    return result.x if result.success else center


def selection(tournament, trials, blend_trials):
    plans = advanced(tournament, trials)
    stack = Stack(tournament, plans)
    for date in DEVELOPMENT:
        stack.fold(date)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=533))
    orders = DEVELOPMENT[3:]

    def objective(trial):
        cfg = dict(mode=trial.suggest_categorical("mode", list(MODES)),
                   cap=trial.suggest_categorical("cap", [.17, .29, .48, .8]),
                   bias=trial.suggest_categorical("bias", [False, True]),
                   half_life=trial.suggest_categorical("half_life", [95, 180, 340, 670]),
                   season=trial.suggest_categorical("season", [0., .8, 2.4]),
                   limit=trial.suggest_categorical("limit", [.33, .58, .82, 1.]),
                   penalty=trial.suggest_float("penalty", .0015, .045, log=True),
                   shrink=trial.suggest_categorical("shrink", [1., 2.5, 6.]))
        by_date = evaluate_dates(tournament, orders, {d: stack.forecast(d, cfg) for d in orders})
        gains = np.array([v["reference"] - v["candidate"] for v in by_date.values()])
        trial.set_user_attr("folds", by_date)
        return float(-gains.mean() + .27*gains.std() + .18*np.maximum(0, -gains).mean())

    study.enqueue_trial(dict(mode="global", cap=.29, bias=False, half_life=340, season=.8, limit=.58,
                             penalty=.006, shrink=2.5))
    study.optimize(objective, n_trials=blend_trials)
    best = study.best_trial
    lock = dict(version=tournament.version, uses_incumbent=bool(tournament.reference), config=best.params,
                finalists=plans, trial=best.number, loss=best.value, development=best.user_attrs["folds"],
                trials=[dict(number=t.number, value=t.value, config=t.params, **t.user_attrs) for t in study.trials])
    json_write(DIR / "locked_selection.json", lock)
    print("Locked", best.params, "development objective", best.value, flush=True)


def evaluate_dates(tournament, dates, forecast):
    scores = {}
    for date in dates:
        actual = tournament.actual(date)
        base = tournament.reference.get(date)
        if base is None:
            base = tournament.data.seasonal(tournament.dates[date], tournament.rows)
        scores[date] = dict(reference=rmsle(actual, base), candidate=rmsle(actual, forecast[date]))
    return scores


def inspect_errors(stack, dates, preds):
    t = stack.tournament
    shapes = {}
    for date in dates:
        x, actual, _ = stack.fold(date)
        forecast = preds[date]
        base = t.reference.get(date, x[:, 0])
        day, store, family = t.data.coordinates(t.dates[date], t.rows)
        labels = {
            "family": t.data.families[family], "store": t.data.stores.store_nbr.to_numpy()[store],
            "cluster": t.data.stores.cluster.to_numpy()[store], "horizon": day - t.dates[date],
            "size_at_issue": np.digitize(x[:, 2], [.05, .7, 2.5, 5.5]),
            "promotion": np.digitize(x[:, 4], [.01, 1.4, 3.]),
            "zero_sales": np.where(actual == 0, "zero", "nonzero"),
            "intermittence_at_issue": np.digitize(x[:, 1], [.1, .45, .85, .98]),
            "volatility_at_issue": np.digitize(x[:, 3], [.30, .75, 1.45]),
        }
        valid = np.isfinite(actual)
        for axis, tags in labels.items():
            frame = pd.DataFrame(dict(group=tags[valid], count=1, baseline=(actual[valid]-base[valid])**2,
                                      candidate=(actual[valid]-forecast[valid])**2)).groupby("group").sum()
            shapes[axis] = frame if axis not in shapes else shapes[axis].add(frame, fill_value=0)
    return {axis: [dict(group=str(group), count=int(row["count"]), share=float(row["candidate"]/frame.candidate.sum()),
                        squared_log_error=float(row["candidate"]),
                        delta_squared_log_error=float(row["candidate"]-row["baseline"]))
                   for group, row in frame.sort_values("candidate", ascending=False).iterrows()]
            for axis, frame in shapes.items()}


def baseline_interval(tournament, dates, preds):
    effects = []
    for date in dates:
        x = tournament.data.features(tournament.dates[date], tournament.rows)
        y = tournament.actual(date)
        base = tournament.reference.get(date, x[:, 0])
        error = ((y-base)**2 - (y-preds[date])**2).reshape(HORIZON, *tournament.data.shape)
        effects.append(np.nanmean(error, axis=(0, 2)))
    delta = np.asarray(effects)
    rng = np.random.default_rng(816)
    draws = [delta[np.ix_(rng.integers(0, len(dates), len(dates)),
                         rng.integers(0, delta.shape[1], delta.shape[1]))].mean() for _ in range(2500)]
    return np.quantile(draws, [.025, .975]).tolist()


def audit(tournament, stack=None):
    lock = read(DIR / "locked_selection.json")
    if lock["version"] != tournament.version or bool(tournament.reference) != lock["uses_incumbent"]:
        raise ValueError("Data, reference availability or forecast code changed after selection")
    stack = Stack(tournament, lock["finalists"]) if stack is None else stack
    dates = HOLDOUT + DIAGNOSTIC
    preds = {d: stack.forecast(d, lock["config"]) for d in dates}
    by_date = evaluate_dates(tournament, dates, preds)
    old = {}
    if OLD_CANDIDATE.exists():
        with np.load(OLD_CANDIDATE) as archive:
            old = {str(d): a.ravel() for d, a in zip(archive["dates"], archive["forecast"])}
            old["2016-08-15"] = archive["august"].ravel()
    for date in set(dates) & old.keys():
        by_date[date]["v18_historical"] = rmsle(tournament.actual(date), old[date])
    primary = {name: float(np.sqrt(np.mean([by_date[d][name]**2 for d in HOLDOUT])))
               for name in by_date[HOLDOUT[-1]] if all(name in by_date[d] for d in HOLDOUT)}
    comparators = {name: {d: rmsle(tournament.actual(d), stack.fold(d)[2][name]) for d in dates}
                   for name in stack.names}
    interval = baseline_interval(tournament, HOLDOUT, preds)
    gates = dict(pooled=primary["candidate"] < primary["reference"],
                 latest=by_date[HOLDOUT[-1]]["candidate"] < by_date[HOLDOUT[-1]]["reference"],
                 majority=sum(by_date[d]["candidate"] < by_date[d]["reference"] for d in HOLDOUT) >= 3,
                 interval=interval[0] > 0,
                 stress=all(by_date[d]["candidate"] <= by_date[d]["reference"] + .0015 for d in DIAGNOSTIC),
                 previous_candidate=("v18_historical" not in primary or primary["candidate"] < primary["v18_historical"]))
    evaluation = dict(reference=V15 if tournament.reference else "matched_weekday_baseline",
                      all_folds=by_date, holdout=primary, finalists=comparators,
                      log_mse_gain_interval=interval, gates=gates, recommend=all(gates.values()),
                      independent_for_v25_only=True, development=lock["development"],
                      residual_rule=getattr(stack, "rule", None),
                      error_contribution=inspect_errors(stack, HOLDOUT, preds))
    json_write(DIR / "evaluation.json", evaluation)
    save_checkpoint(DIR / "validation.joblib", dict(forecasts=preds, actual={d: tournament.actual(d) for d in dates},
                                                     configuration=lock["config"]))
    print("Holdout", primary, "gates", gates, flush=True)
    return evaluation


def submission(directory, frame, label):
    path = directory / (label + ".csv")
    tmp = path.with_suffix(".tmp")
    frame.to_csv(tmp, index=False, float_format="%.9f")
    return path, tmp


def comparison(target, sample, ignored):
    values = target.set_index("id").loc[sample.id, "sales"].to_numpy()
    history, invalid = [], []
    for path in sorted(ROOT.rglob("submission*.csv")):
        if path.resolve() in ignored or ".git" in path.parts or "python_packages" in path.parts:
            continue
        try:
            df = pd.read_csv(path)
            if set(df) != {"id", "sales"} or df.id.duplicated().any() or set(df.id) != set(sample.id):
                raise ValueError("Unexpected ids or columns")
            old = df.set_index("id").loc[sample.id, "sales"].to_numpy()
            if not np.isfinite(old).all() or (old < 0).any():
                raise ValueError("Invalid sales")
        except (OSError, ValueError, TypeError) as error:
            invalid.append(dict(path=str(path.relative_to(ROOT)), reason=str(error)))
            continue
        delta = np.abs(values-old)
        correlation = float(np.corrcoef(values, old)[0, 1]) if np.std(values) and np.std(old) else None
        history.append(dict(path=path.relative_to(ROOT).as_posix(), sha256=digest(path),
                            correlation=correlation, mae=float(delta.mean()), changed=float(np.mean(delta > 1e-8)),
                            exact=bool(np.all(delta == 0)), numerically_identical=bool(np.all(delta <= 1e-8))))
    return history, invalid


def export(tournament, stack=None):
    lock = read(DIR / "locked_selection.json")
    if lock["version"] != tournament.version or bool(tournament.reference) != lock["uses_incumbent"]:
        raise ValueError("Re-run selection after changing forecast inputs")
    evaluation = read(DIR / "evaluation.json")
    stack = Stack(tournament, lock["finalists"]) if stack is None else stack
    if evaluation["residual_rule"] != getattr(stack, "rule", None):
        raise ValueError("Export must use the same residual rule as the audit")
    date = tournament.production
    training = tuple(sorted(set(DEVELOPMENT + HOLDOUT + DIAGNOSTIC)))
    weights = stack.train(date, lock["config"], training)
    forecast = stack.forecast(date, lock["config"], weights=weights)
    data = tournament.data
    date_idx, store, family = data.keys(data.test)
    sales = np.expm1(forecast.reshape(HORIZON, *data.shape)[date_idx-data.issue-1, store, family])
    if len(sales) != 28512 or not np.isfinite(sales).all() or (sales < 0).any():
        raise ValueError("Invalid production sales")
    output = pd.DataFrame(dict(id=data.test.id, sales=sales)).set_index("id").loc[data.sample.id].reset_index()
    label = "submission_best" if evaluation["recommend"] else "submission_v25_research"
    path, tmp = submission(DIR, output, label)
    roundtrip = pd.read_csv(tmp)
    if list(roundtrip) != ["id", "sales"] or not roundtrip.id.equals(data.sample.id):
        raise ValueError("CSV did not survive round trip with the required order and headers")
    history, invalid = comparison(roundtrip, data.sample, {path.resolve()})
    duplicates = [r["path"] for r in history if r["numerically_identical"]]
    if duplicates:
        tmp.unlink()
        raise ValueError(f"Output duplicates existing predictions: {duplicates}")
    tmp.replace(path)
    save_checkpoint(DIR / "production.joblib", dict(forecast=forecast, weights=weights,
                                                     training=training, config=lock["config"], finalists=lock["finalists"],
                                                     residual_rule=getattr(stack, "rule", None)))
    json_write(DIR / "submission_manifest.json", dict(path=path.relative_to(ROOT).as_posix(),
                  rows=len(output), sha256=digest(path), history=history, invalid_history=invalid,
                  recommendation=evaluation["recommend"], reference_file="submission_best.csv" if tournament.reference else None))
    print("Wrote", path, "compared with", len(history), "historical files", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("qualify", "select", "audit", "export"))
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--trials", type=int, default=14)
    parser.add_argument("--blend-trials", type=int, default=42)
    args = parser.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    local_optional_packages()
    with threadpool_limits(limits=args.threads):
        tournament = Tournament(args.threads)
        if args.stage == "qualify":
            qualify(tournament)
        elif args.stage == "select":
            selection(tournament, args.trials, args.blend_trials)
        elif args.stage == "audit":
            audit(tournament)
        else:
            export(tournament)


if __name__ == "__main__":
    main()
