"""Cross-fit alternatives for the groups contributing most to v15 log error."""

import argparse
from functools import lru_cache
from itertools import product
from hashlib import sha256
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from src.demand_v25 import HORIZON, mean
from src.ensemble_v25 import (
    DEVELOPMENT, DIAGNOSTIC, HOLDOUT, Stack, audit, evaluate_dates, export, read,
)
from src.tournament_v25 import ARCHIVE, DIR, Tournament, digest, json_write, save_checkpoint


PROFILES = {
    "pooled_bias": ("ridge", 480, .0),
    "conditional_delta": ("light", 310, .3),
    "occurrence_amount": ("hurdle", 390, .5),
    "calendar_delta": ("light", 650, 2.2),
}
DEV_SCORE = DEVELOPMENT[3:]


class Residual:
    def __init__(self, tournament):
        self.t = tournament
        self.data = tournament.data
        self.training = tuple(sorted(set(tournament.reference) - set(HOLDOUT + DIAGNOSTIC + (tournament.production,))))
        self.version = sha256((tournament.version + digest(ARCHIVE) + digest(Path(__file__))).encode()).hexdigest()[:16]

    @lru_cache(maxsize=25)
    def features(self, date):
        t, data = self.t, self.data
        cut = t.dates[date]
        x = data.features(cut, t.rows)
        h, s, f = np.unravel_index(t.rows, (HORIZON, *data.shape))
        days = cut + 1 + h
        pred = t.reference[date].reshape(HORIZON, *data.shape)
        baseline = pred.ravel()
        recent = data.observed[cut - 55:cut + 1]
        activity = data.activity[cut - 55:cut + 1]
        old_center = data.recent[28][cut]
        last_year = data.observed[days-364, s, f]
        dow = data.weekday[days]
        cluster = data.cluster[s]
        level = x[:, 2]
        rate = x[:, 1]
        lag = np.arange(cut, cut - 56, -1)
        age = np.arange(56, dtype=np.float32)
        last_positive = np.min(np.where(activity[::-1] > 0, age[:, None, None], 56), axis=0)
        dows = np.stack([mean(recent[data.weekday[lag[::-1]] == day], axis=0) for day in range(7)])
        normalized = (pred - old_center[None]).clip(-2, 2)
        cluster_shift = np.stack([normalized[:, data.cluster == c].mean(axis=1)
                                  for c in range(1+data.cluster.max())], axis=1)
        local_promo = data.plan[cut+1:cut+1+HORIZON]
        weekday_plan = np.stack([mean(data.plan[lag[data.weekday[lag] == day]], axis=0) for day in range(7)])
        latest_promo = local_promo[h, s, f]
        support = np.max(data.plan[cut-182:cut+1], axis=0)[s, f]
        expected_support = (latest_promo - support).clip(0)
        history = data.observed[cut-27:cut+1]
        means = mean(history, axis=0)
        volatile_families = mean(data.variation[cut], axis=0)
        ridge = np.column_stack([
            baseline - level, baseline - x[:, 0], rate, rate * (1-rate), x[:, 3], latest_promo,
            latest_promo - weekday_plan[dow, s, f], expected_support, dows[dow, s, f] - level,
            x[:, 17], x[:, 19], x[:, 22], x[:, 23], x[:, 25], x[:, 28], x[:, 29],
            (last_positive[s, f] / 28).clip(0, 2), normalized.mean(axis=1)[h, f],
            normalized.mean(axis=2)[h, s], cluster_shift[h, cluster, f],
            (last_year - data.recent[28][cut - 364, s, f]).clip(-3, 3),
            x[:, 5] / 16, x[:, 12], x[:, 13], x[:, 51], x[:, 53], x[:, 54], x[:, 55],
        ]).astype(np.float32)
        context = np.column_stack([
            ridge, x[:, [0, 4, 7, 8, 9, 10, 11, 14, 15, 20, 31, 32, 36, 38, 39, 43, 47]],
            baseline, volatile_families[f], (means - means.mean(axis=0))[s, f],
            latest_promo * (x[:, 11] < 2), (latest_promo - weekday_plan[dow, s, f]) * (rate < .9),
        ]).astype(np.float32)
        zero = np.column_stack([rate, latest_promo, last_positive[s, f], baseline])
        return ridge, context, zero

    @lru_cache(maxsize=64)
    def fit(self, date, name):
        t = self.t
        cut = t.dates[date]
        prior = [d for d in self.training if t.dates[d] + HORIZON <= cut]
        base = t.reference[date]
        if len(prior) < 4:
            return np.zeros_like(base)
        key = DIR / "residual" / self.version / date / (name + ".joblib")
        if key.exists():
            return load_prediction(key)
        method, half_life, season = PROFILES[name]
        test_ridge, test_context, test_zero = self.features(date)
        rng = np.random.default_rng(79)
        x, y, weight, old = [], [], [], []
        for d in prior:
            features = self.features(d)
            actual = t.actual(d)
            chosen = rng.choice(np.flatnonzero(np.isfinite(actual)), 7800, replace=False)
            deviation = cut - t.dates[d]
            emphasis = np.exp2(-deviation / half_life) * (
                1 + season * max(0., np.cos(deviation*2*np.pi/365.25))**4)
            loss_group = 1 + .35 * (features[2][chosen, 3] < 4) + .18 * (features[2][chosen, 0] < .85)
            x.append(features[method != "ridge"][chosen])
            y.append(actual[chosen])
            old.append(t.reference[d][chosen])
            weight.append(emphasis * loss_group)
        x, y, old, weight = map(np.concatenate, (x, y, old, weight))
        models = {}
        if method == "ridge":
            model = Ridge(alpha=1400.).fit(np.nan_to_num(x), (y-old).clip(-2., 2.), sample_weight=weight)
            delta = model.predict(np.nan_to_num(test_ridge))
            models["ridge"] = model
        elif method == "hurdle":
            gate = lgb.LGBMClassifier(**self.params(70, 17))
            gate.fit(x, y > 0, sample_weight=weight)
            active = y > 0
            model = lgb.LGBMRegressor(**self.params(105, 19))
            # The recent frequency supplies a shrunk starting point for
            # positive magnitude when the reference mixes positive/zero days.
            p = x[:, 2].clip(.35, 1.)
            model.fit(x[active], (y - old/p)[active].clip(-2.4, 2.4), sample_weight=weight[active])
            q = gate.booster_.predict(test_context, num_threads=t.threads)
            magnitude = base/test_zero[:, 0].clip(.35, 1.)
            proposed = q * (magnitude + model.booster_.predict(test_context, num_threads=t.threads)).clip(0)
            delta = proposed - base
            models.update(gate=gate, magnitude=model)
        else:
            model = lgb.LGBMRegressor(**self.params(125, 23))
            model.fit(x, (y-old).clip(-2.2, 2.2), sample_weight=weight)
            delta = model.booster_.predict(test_context, num_threads=t.threads)
            models["tree"] = model
        save_checkpoint(key, dict(models=models, delta=delta.astype(np.float32), date=date, profile=name,
                                  training=prior, rows=len(x)))
        print(f"Residual {date} {name} fit on {len(x):,} out-of-fold rows", flush=True)
        return delta

    def params(self, rounds, leaves):
        return dict(n_estimators=rounds, num_leaves=leaves, learning_rate=.045,
                    min_child_samples=160, n_jobs=self.t.threads, reg_lambda=12.,
                    max_bin=127, verbosity=-1, force_col_wise=True, random_state=497)

    def apply(self, date, original, rule):
        if rule is None:
            return original
        delta = self.fit(date, rule["profile"]).clip(-rule["cap"], rule["cap"])
        _, _, attributes = self.features(date)
        if rule["scope"] == "low_volume":
            delta = delta * (attributes[:, 3] < 4.3)
        elif rule["scope"] == "intermittent":
            delta = delta * (.45 + .55*(attributes[:, 0] < .94))
        elif rule["scope"] == "promoted":
            delta = delta * (.35 + .65*(attributes[:, 1] > 0))
        return (original + rule["alpha"] * delta).clip(0)


def load_prediction(path):
    import joblib
    return joblib.load(path)["delta"]


class TargetedStack(Stack):
    def __init__(self, tournament, lock, rule):
        super().__init__(tournament, lock["finalists"])
        self.residual = Residual(tournament)
        self.rule = rule

    def forecast(self, date, config, training=DEVELOPMENT, weights=None):
        return self.residual.apply(date, super().forecast(date, config, training, weights), self.rule)


def select_residual(t, lock):
    stack = Stack(t, lock["finalists"])
    original = {d: stack.forecast(d, lock["config"]) for d in DEV_SCORE}
    residual = Residual(t)
    for profile, date in product(PROFILES, DEV_SCORE):
        residual.fit(date, profile)
    scores = evaluate_dates(t, DEV_SCORE, original)
    trials = []
    for profile, cap, alpha, scope in product(PROFILES, (.16, .34, .65), (.22, .45, .72),
                                             ("all", "low_volume", "intermittent", "promoted")):
        rule = dict(profile=profile, cap=cap, alpha=alpha, scope=scope)
        pred = {d: residual.apply(d, original[d], rule) for d in DEV_SCORE}
        new = evaluate_dates(t, DEV_SCORE, pred)
        gains = np.array([scores[d]["candidate"]-new[d]["candidate"] for d in DEV_SCORE])
        objective = float(gains.mean() - .33*gains.std() - .18*np.maximum(0, -gains).mean())
        trials.append(dict(rule=rule, objective=objective, folds=new))
    trials.sort(key=lambda trial: trial["objective"], reverse=True)
    selected = trials[0] if trials[0]["objective"] > .000015 else None
    result = dict(selected=selected, trials=trials, base=scores, stack_version=lock["version"])
    json_write(DIR / "residual_selection.json", result)
    print("Residual selected", None if selected is None else (selected["rule"], selected["objective"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "select", "audit", "export"))
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    from src.tournament_v25 import local_optional_packages
    local_optional_packages()
    with threadpool_limits(limits=args.threads):
        t = Tournament(args.threads)
        if not t.reference:
            raise ValueError("Residual cross-fitting requires the v15 forecast archive")
        if args.stage == "prepare":
            residual = Residual(t)
            for profile, date in product(PROFILES, DEV_SCORE):
                residual.fit(date, profile)
            return
        lock = read(DIR / "locked_selection.json")
        if args.stage == "select":
            select_residual(t, lock)
            return
        report = read(DIR / "residual_selection.json")
        if report["stack_version"] != lock["version"]:
            raise ValueError("Residual selection belongs to a different tournament")
        rule = report["selected"]["rule"] if report["selected"] else None
        stack = TargetedStack(t, lock, rule)
        if args.stage == "audit":
            audit(t, stack=stack)
        else:
            export(t, stack=stack)


if __name__ == "__main__":
    main()
