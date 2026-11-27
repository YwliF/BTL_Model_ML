"""Joint trajectory regression and independent horizon models for retail demand."""

import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from src.demand_v25 import HORIZON
from src.tournament_v25 import DIR, PILOT, Tournament, digest, json_write, rmsle, save_checkpoint


@dataclass(frozen=True)
class CurveConfig:
    days: int
    half_life: int
    alpha: float
    rank: int
    separate: bool = False


PROFILES = {
    "joint_full": CurveConfig(0, 520, 65, 10),
    "joint_recent": CurveConfig(610, 230, 45, 7),
    "joint_low_rank": CurveConfig(860, 380, 115, 4),
    "each_day": CurveConfig(760, 285, 85, HORIZON, True),
}


class Curves:
    def __init__(self, tournament):
        self.t = tournament
        self.version = sha256((tournament.version + digest(Path(__file__))).encode()).hexdigest()[:16]
        self.series = np.arange(np.prod(self.t.data.shape))

    def features(self, cut, series):
        rows = (np.arange(HORIZON)[:, None] * len(self.series) + series[None]).ravel()
        all_days = np.transpose(self.t.data.features(cut, rows).reshape(HORIZON, len(series), -1), (1, 0, 2))
        y = self.t.data.target(cut, rows).reshape(HORIZON, len(series)).T
        origin = all_days[:, 0]
        family = np.eye(33, dtype=np.float32)[origin[:, 7].astype(int)]
        anchor = all_days[..., 0].copy()
        promo = all_days[..., 4]
        p = promo.mean(axis=1, keepdims=True)
        daily = all_days[:, :, [4, 9, 11, 23, 24, 25, 27, 30, 31, 38, 41, 51, 55]]
        selected = origin[:, [1, 2, 3, 12, 13, 15, 16, 17, 18, 19, 20, 21, 22, 40, 43, 46, 47, 48, 49]]
        columns = np.column_stack([
            selected, p, np.max(promo, axis=1), (promo > 0).mean(axis=1),
            promo.reshape(-1, 4, 4).mean(axis=2), (promo - p).std(axis=1),
            family, family * origin[:, [2]] / 6, family * p / 3,
        ])
        return np.nan_to_num(columns).clip(-10, 10), np.nan_to_num(daily).clip(-10, 10), y - anchor, anchor

    def fit(self, date, name, cfg):
        path = DIR / "curves" / self.version / date / (name + ".joblib")
        if path.exists():
            return joblib.load(path)["prediction"]
        cut = self.t.dates[date]
        start = max(365, cut - cfg.days) if cfg.days else 365
        origins = np.arange(cut - HORIZON, start - 1, -12)
        rng = np.random.default_rng(587)
        x, dynamic, y, weight = [], [], [], []
        for origin in origins:
            chosen = rng.choice(self.series, size=270, replace=False)
            features, daily, target, _ = self.features(origin, chosen)
            x.append(features)
            dynamic.append(daily)
            y.append(target)
            weight.append(np.full(len(chosen), np.exp2(-(cut-origin)/cfg.half_life)))
        x, dynamic, y, weight = map(np.concatenate, (x, dynamic, y, weight))
        fx, dx, _, anchor = self.features(cut, self.series)
        models = []
        if cfg.separate:
            forecasts = []
            for h in range(HORIZON):
                valid = np.isfinite(y[:, h])
                model = Ridge(alpha=cfg.alpha).fit(np.column_stack((x, dynamic[:, h]))[valid], y[valid, h],
                                                   sample_weight=weight[valid])
                forecasts.append(model.predict(np.column_stack((fx, dx[:, h]))))
                models.append(model)
            forecast = np.column_stack(forecasts)
            basis = None
        else:
            good = np.isfinite(y)
            # Estimate a shared basis from complete training labels, then fit
            # coefficients projected from the observed positions of each path.
            _, _, basis = np.linalg.svd(y[good.all(axis=1)].astype(np.float64) * weight[good.all(axis=1), None] ** .5,
                                        full_matrices=False)
            basis = basis[:cfg.rank].T
            gram = np.einsum("ni,ij,ik->njk", good, basis, basis) + .03*np.eye(cfg.rank)
            target = (np.where(good, y, 0) @ basis)[..., None]
            coefficients = np.linalg.solve(gram, target)[..., 0]
            profile = dynamic[:, :, [0, 3, 7, 8, 9, 10, 11]]
            test_profile = dx[:, :, [0, 3, 7, 8, 9, 10, 11]]
            features = np.column_stack((x, np.einsum("nhk,hr->nkr", profile, basis).reshape(len(x), -1)))
            test = np.column_stack((fx, np.einsum("nhk,hr->nkr", test_profile, basis).reshape(len(fx), -1)))
            model = Ridge(alpha=cfg.alpha).fit(features, coefficients, sample_weight=weight)
            forecast = model.predict(test) @ basis.T
            models.append(model)
        forecast = (anchor + forecast).clip(0).T.ravel().astype(np.float32)
        self.t.validate_forecast(forecast)
        save_checkpoint(path, dict(models=models, basis=basis, prediction=forecast, date=date,
                                   rows=len(y), last_origin=str(self.t.data.dates[origins.max()].date()),
                                   name=name, config=asdict(cfg)))
        print(f"Trajectory {date} {name} rmsle={rmsle(self.t.actual(date), forecast):.6f} paths={len(y):,}", flush=True)
        return forecast


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    with threadpool_limits(limits=args.threads):
        t = Tournament(args.threads)
        curves = Curves(t)
        results = {}
        for name, profile in PROFILES.items():
            scores = {}
            for date in PILOT:
                p = curves.fit(date, name, profile)
                y = t.actual(date)
                scores[date] = dict(rmsle=rmsle(y, p))
                if date in t.reference:
                    scores[date]["blend_rmsle"] = rmsle(y, .75*t.reference[date]+.25*p)
            results[name] = scores
        json_write(DIR / "trajectory_screen.json", results)


if __name__ == "__main__":
    main()
