"""Run a checkpointed classical ML tournament on shared 16-day forecast origins."""

import argparse
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import json
import os
import sys

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge, TweedieRegressor
from threadpoolctl import threadpool_limits

from src.demand_v25 import Demand, HORIZON, INPUTS, ROOT


DIR = ROOT / "models" / "v25_experiments"
PILOT = ("2016-08-31", "2017-02-24", "2017-04-29")
DEVELOPMENT = ("2016-07-30", "2016-08-31", "2016-09-16", "2016-10-02", "2016-11-03",
               "2017-01-23", "2017-02-24", "2017-03-12", "2017-04-13", "2017-04-29", "2017-05-15")
HOLDOUT = ("2017-06-12", "2017-06-28", "2017-07-14", "2017-07-30")
DIAGNOSTIC = ("2016-08-15", "2016-12-05", "2017-05-31")
ARCHIVE = ROOT / "models" / "v20_experiments" / "baseline_oof.npz"
OLD_CANDIDATE = ROOT / "models" / "v24_experiments" / "submission_v18_oof.npz"
CORE = np.array([0, 1, 2, 3, 4, 5, 7, 9, 10, 11, 12, 13, 14, 15, 17, 18, 20,
                 22, 23, 24, 25, 27, 28, 30, 31, 38, 41, 43, 45, 50, 51, 53, 54, 55])


@dataclass(frozen=True)
class Config:
    method: str
    window: int = 0
    half_life: int = 440
    months: float = .45
    budget: int = 100_000
    rounds: int = 160
    leaves: int = 47
    seed: int = 137
    core: bool = False


CONFIGS = {
    "global_light": Config("light"),
    "global_cat": Config("cat", rounds=130, leaves=7),
    "global_xgb": Config("xgb", rounds=135, leaves=5),
    "global_hist": Config("hist", rounds=115),
    "traffic_decomposition": Config("traffic", rounds=155, leaves=39),
    "sparse_hurdle": Config("hurdle", window=620, half_life=230, rounds=135),
    "activity_experts": Config("specialized", window=780, half_life=290, rounds=120),
    "horizon_experts": Config("horizon", window=780, half_life=290, rounds=120),
    "extra_trees": Config("extra", budget=55_000, rounds=48, core=True),
    "regularized_ridge": Config("ridge", rounds=1),
    "tweedie": Config("tweedie", window=660, budget=55_000, core=True),
}


def json_write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def digest(path):
    with path.open("rb") as handle:
        return sha256(handle.read()).hexdigest()


def rmsle(actual, prediction):
    valid = np.isfinite(actual)
    return float(np.sqrt(np.mean((actual[valid].astype(np.float64) - prediction[valid]) ** 2)))


def save_checkpoint(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    joblib.dump(record, tmp, compress=2)
    tmp.replace(path)


def local_optional_packages():
    path = DIR.parent / "v23_experiments" / "python_packages"
    if path.is_dir():
        sys.path.append(str(path))


class Tournament:
    def __init__(self, threads):
        self.threads = threads
        self.data = Demand()
        self.rows = np.arange(HORIZON * np.prod(self.data.shape))
        self.dates = dict(zip(self.data.dates.strftime("%Y-%m-%d"), range(len(self.data.dates))))
        self.production = str(self.data.dates[self.data.issue].date())
        self.reference = {}
        if ARCHIVE.exists():
            with np.load(ARCHIVE) as archive:
                for date, y, forecast in zip(archive["dates"], archive["actual"], archive["forecast"]):
                    np.testing.assert_allclose(y.ravel(), self.actual(date), atol=2e-6, rtol=0, equal_nan=True)
                    self.reference[str(date)] = forecast.ravel()
                self.reference[self.production] = archive["production"].ravel()
            if (ROOT / "submission_best.csv").exists():
                old = pd.read_csv(ROOT / "submission_best.csv").set_index("id")
                indices = np.ravel_multi_index(
                    self.data.keys(self.data.test) - np.array([self.data.issue + 1, 0, 0])[:, None],
                    (HORIZON, *self.data.shape),
                )
                np.testing.assert_allclose(np.expm1(self.reference[self.production][indices]),
                                           old.loc[self.data.test.id, "sales"], atol=.003, rtol=1e-6)
        files = [ROOT / "data" / (name + ".csv") for name in INPUTS]
        files += [Path(__file__), Path(__file__).with_name("demand_v25.py")]
        self.version = sha256("".join(digest(p) for p in files).encode()).hexdigest()[:16]

    def actual(self, date):
        return self.data.target(self.dates[date], self.rows)

    def origin_list(self, cut, cfg):
        start = max(365, cut - cfg.window) if cfg.window else 365
        end = cut - HORIZON
        return np.arange(end, start - 1, -7)[::-1] + np.resize([0, -3, -1, -4, -2], (end-start)//7+1)

    def dataset(self, cut, cfg):
        ds_key = dict(window=cfg.window, budget=cfg.budget)
        path = DIR / "datasets" / self.version / f"{cut}-{cfg.window}-{cfg.budget}.joblib"
        if path.exists():
            return joblib.load(path)
        origins = self.origin_list(cut, cfg)
        count = max(1, cfg.budget // len(origins))
        rng = np.random.default_rng(391)
        width = self.data.features(origins[0], self.rows[:1]).shape[1]
        x = np.empty((len(origins) * count, width), dtype=np.float32)
        y = np.empty(len(x), dtype=np.float32)
        tr = np.empty_like(y)
        history = np.repeat(origins, count).astype(np.int16)
        for i, origin in enumerate(origins):
            # Use every horizon at every origin and sample store/family uniformly.
            indices = rng.choice(len(self.rows), size=count, replace=False)
            sl = slice(i * count, (i + 1) * count)
            x[sl] = self.data.features(origin, indices)
            y[sl] = self.data.target(origin, indices)
            days, stores, _ = self.data.coordinates(origin, indices)
            tr[sl] = self.data.log_traffic[days, stores]
        valid = np.isfinite(y)
        record = dict(x=x[valid], y=y[valid], traffic=tr[valid], origin=history[valid], policy=ds_key)
        save_checkpoint(path, record)
        return record

    def regressor(self, cfg):
        if cfg.method == "cat":
            from catboost import CatBoostRegressor
            return CatBoostRegressor(iterations=cfg.rounds, depth=cfg.leaves, learning_rate=.075,
                                     verbose=False, allow_writing_files=False,
                                     random_seed=cfg.seed, thread_count=self.threads)
        if cfg.method == "xgb":
            from xgboost import XGBRegressor
            return XGBRegressor(n_estimators=cfg.rounds, max_depth=cfg.leaves, learning_rate=.075,
                                n_jobs=self.threads, random_state=cfg.seed, tree_method="hist",
                                subsample=.85, colsample_bytree=.85, reg_lambda=4)
        if cfg.method == "hist":
            return HistGradientBoostingRegressor(max_iter=cfg.rounds, learning_rate=.085,
                                                 max_leaf_nodes=cfg.leaves, l2_regularization=4,
                                                 early_stopping=False, random_state=cfg.seed, max_bins=127)
        if cfg.method == "extra":
            return ExtraTreesRegressor(n_estimators=cfg.rounds, max_depth=16, max_features=.75,
                                      min_samples_leaf=28, n_jobs=self.threads, random_state=cfg.seed)
        return lgb.LGBMRegressor(n_estimators=cfg.rounds, learning_rate=.07, num_leaves=cfg.leaves,
                                 min_child_samples=100, subsample=.85, subsample_freq=1,
                                 colsample_bytree=.85, reg_lambda=5., random_state=cfg.seed,
                                 n_jobs=self.threads, max_bin=127, verbosity=-1, force_col_wise=True)

    def traffic_forecast(self, cut, cfg):
        h, s = np.unravel_index(np.arange(HORIZON*self.data.shape[0]), (HORIZON, self.data.shape[0]))
        features, target = [], []
        for origin in self.origin_list(cut, cfg):
            days = origin + 1 + h
            x, anchor = self.data.traffic_features(origin, days, s)
            y = self.data.log_traffic[days, s] - anchor
            valid = np.isfinite(y)
            features.append(x[valid])
            target.append(y[valid])
        model = self.regressor(replace(cfg, method="light", leaves=23, rounds=115))
        model.fit(np.concatenate(features), np.concatenate(target))
        x, _ = self.data.traffic_features(cut, cut + 1 + h, s)
        return model, np.repeat(predict(model, x, self.threads).clip(-.8, .8), self.data.shape[1])

    def fit(self, date, name, cfg):
        cut = self.dates[date]
        key = sha256(repr((cfg, self.threads)).encode()).hexdigest()[:12]
        path = DIR / "fits" / self.version / date / f"{name}-{key}.joblib"
        if path.exists():
            return joblib.load(path)["prediction"]
        started = perf_counter()
        pack = self.dataset(cut, cfg)
        x, y, origins = pack["x"], pack["y"], pack["origin"]
        out = self.data.features(cut, self.rows)
        weights = np.exp2(-(cut - origins) / cfg.half_life) * (
            1 + cfg.months * np.maximum(0, np.cos((cut - origins) * 2 * np.pi / 365.25)) ** 2)
        base, forecast_base = x[:, 0], out[:, 0]
        columns = CORE if cfg.core else slice(None)
        z, zout = x[:, columns], out[:, columns]
        models = {}
        if cfg.method in ("ridge", "tweedie"):
            z, zout = linear_design(x), linear_design(out)
            if cfg.method == "ridge":
                model = Ridge(alpha=80.).fit(z, y - base, sample_weight=weights)
                forecast = forecast_base + model.predict(zout)
            else:
                # Positive normalized target approximates multiplicative demand changes.
                relative = np.exp((y - base).clip(-8, 4))
                model = TweedieRegressor(power=1.35, alpha=.075, link="log", max_iter=55)
                model.fit(z, relative, sample_weight=weights)
                forecast = forecast_base + np.log(model.predict(zout).clip(.1, 5)) * .65
            models["regressor"] = model
        elif cfg.method in ("specialized", "horizon"):
            if cfg.method == "specialized":
                group, test_group = np.digitize(x[:, 1], [.35, .88]), np.digitize(out[:, 1], [.35, .88])
            else:
                group, test_group = (x[:, 5] - 1) // 4, (out[:, 5] - 1) // 4
            model = self.regressor(replace(cfg, method="light", rounds=max(cfg.rounds // 2, 50)))
            model.fit(z, y - base, sample_weight=weights)
            forecast = forecast_base + predict(model, zout, self.threads)
            models["pooled"] = model
            for group_id in np.unique(test_group):
                use, test = group == group_id, test_group == group_id
                model = self.regressor(replace(cfg, method="light", leaves=min(cfg.leaves, 31)))
                model.fit(z[use], y[use] - base[use], sample_weight=weights[use])
                proposal = forecast_base[test] + predict(model, zout[test], self.threads)
                forecast[test] = .45 * forecast[test] + .55 * proposal
                models[f"group{group_id:g}"] = model
        elif cfg.method == "hurdle":
            active = y > 0
            gate = lgb.LGBMClassifier(n_estimators=cfg.rounds, learning_rate=.07, num_leaves=31,
                                      min_child_samples=100, reg_lambda=6., max_bin=127,
                                      random_state=cfg.seed, n_jobs=self.threads, verbosity=-1)
            gate.fit(z, active, sample_weight=weights)
            model = self.regressor(cfg)
            model.fit(z[active], (y - base)[active], sample_weight=weights[active])
            probability = gate.booster_.predict(zout, num_threads=self.threads)
            forecast = probability * (forecast_base + predict(model, zout, self.threads)).clip(0)
            models.update(gate=gate, positive=model)
        else:
            adjustment = 0.
            target = y - base
            if cfg.method == "traffic":
                # Future transactions enter only as labels. At inference the independently
                # fitted traffic model supplies the missing component.
                traffic, movement = self.traffic_forecast(cut, cfg)
                elasticity = .65 * x[:, 1] * np.clip(base / 3, 0, 1)
                target = target - elasticity * np.nan_to_num(pack["traffic"] - x[:, 41], nan=0.).clip(-1, 1)
                adjustment = movement * .65 * out[:, 1] * np.clip(forecast_base / 3, 0, 1)
                models["traffic"] = traffic
            model = self.regressor(cfg)
            if cfg.method == "extra":
                z, zout = np.nan_to_num(z), np.nan_to_num(zout)
            model.fit(z, target, sample_weight=weights)
            forecast = forecast_base + adjustment + predict(model, zout, self.threads)
            models["regressor"] = model
        forecast = np.asarray(forecast.clip(0), dtype=np.float32)
        self.validate_forecast(forecast)
        truth = self.actual(date)
        value = rmsle(truth, forecast) if np.isfinite(truth).any() else None
        meta = dict(date=date, name=name, config=asdict(cfg), rmsle=value, rows=len(x), model_count=len(models),
                    seconds=round(perf_counter()-started, 2), last_training_origin=str(self.data.dates[origins.max()].date()))
        save_checkpoint(path, dict(models=models, prediction=forecast, meta=meta))
        print(f"{date} {name:<24} rmsle={value} rows={len(x)} sec={meta['seconds']}", flush=True)
        return forecast

    def validate_forecast(self, forecast):
        if forecast.shape != self.rows.shape or not np.isfinite(forecast).all() or (forecast < 0).any():
            raise ValueError("Invalid forecast")


def predict(model, x, threads):
    if isinstance(model, lgb.LGBMRegressor):
        return model.booster_.predict(x, num_threads=threads)
    return model.predict(x)


def linear_design(x):
    numeric = np.nan_to_num(x[:, CORE])
    numeric = (numeric / np.array([
        6, 1, 6, 1, 3, 16, 32, 6, 30, 15, 1, 1, 1300, 1, 2, 2, 3, 3, 3, 3,
        3, 3, 1, 1, 2, 8, 8, 10, 80, 1, 1, 1, 1, 1,
    ], dtype=np.float32)).clip(-5, 5)
    family = np.eye(33, dtype=np.float32)[x[:, 7].astype(int)]
    return np.column_stack((numeric, family, family * x[:, [0]] / 6,
                            family * x[:, [4]] / 3, family * x[:, [9]] / 6))


def screening(tournament, configs=CONFIGS):
    outcomes = []
    failures = []
    for name, cfg in configs.items():
        try:
            for date in PILOT:
                forecast = tournament.fit(date, name, cfg)
                actual = tournament.actual(date)
                outcomes.append(dict(name=name, date=date, rmsle=rmsle(actual, forecast)))
        except ImportError as error:
            failures.append(dict(name=name, reason=str(error)))
            print(f"Unavailable {name}: {error}", flush=True)
    qualified = [name for name in configs if sum(row["name"] == name for row in outcomes) == len(PILOT)]
    ranking = sorted(qualified, key=lambda name: np.mean([row["rmsle"] for row in outcomes if row["name"] == name]))
    json_write(DIR / "screening.json", dict(configs={k: asdict(v) for k, v in configs.items()},
                                                ranking=ranking, folds=outcomes, failures=failures))
    print("Screening ranking", ranking, flush=True)
    return ranking


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("screen", "verify"))
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--models", nargs="+", choices=tuple(CONFIGS))
    args = parser.parse_args()
    local_optional_packages()
    with threadpool_limits(limits=args.threads):
        tournament = Tournament(args.threads)
        if args.stage == "screen":
            screening(tournament, {k: CONFIGS[k] for k in args.models} if args.models else CONFIGS)
        else:
            verify_features(tournament)


def verify_features(tournament):
    data = tournament.data
    cut = data.dates.get_loc("2017-05-15")
    before = data.features(cut, tournament.rows)
    data.log[cut+1:] = 11.
    data.observed[cut+1:] = 11.
    data.sales[cut+1:] = 59999.
    data.log_traffic[cut+1:] = 15.
    data.traffic[cut+1:] = 59999.
    data.oil[cut+1:] = 500.
    after = data.features(cut, tournament.rows)
    np.testing.assert_array_equal(before, after)
    json_write(DIR / "causality.json", dict(date=str(data.dates[cut].date()), rows=len(before),
                                           features=before.shape[1], identical_after_future_mutation=True))
    print(f"Feature causality verified on {len(before):,} rows", flush=True)


if __name__ == "__main__":
    main()
