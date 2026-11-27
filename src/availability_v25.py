"""Evaluate a learned store-availability gate for the direct forecasting experts."""

import argparse
from hashlib import sha256
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
from threadpoolctl import threadpool_limits

from src.demand_v25 import HORIZON
from src.tournament_v25 import CONFIGS, DIR, HOLDOUT, Tournament, digest, json_write, rmsle, save_checkpoint


DATES = ("2016-07-30", "2016-08-15", "2016-08-31", "2016-12-05", "2017-05-15", *HOLDOUT)


class Availability:
    def __init__(self, tournament):
        self.t = tournament
        self.data = tournament.data
        self.plan = self.data.promo.sum(axis=2)
        self.opened = np.any(self.data.sales > 0, axis=2)
        self.valid = np.isfinite(self.data.sales).any(axis=2)
        self.stores = len(self.data.stores)
        self.version = sha256((tournament.version + digest(Path(__file__))).encode()).hexdigest()[:16]

    def features(self, origin):
        days = origin + 1 + np.arange(HORIZON)
        past_plan = self.plan[origin-27:origin+1]
        future = self.plan[days]
        past_open = self.opened[origin-27:origin+1]
        plan = np.concatenate((past_plan, future), axis=0)
        indices = np.arange(len(plan))[:, None]
        prev_promo = np.maximum.accumulate(np.where(plan > 0, indices, -1), axis=0)[28:]
        next_promo = np.minimum.accumulate(np.where(plan > 0, indices, len(plan),)[::-1], axis=0)[::-1][28:]
        prev_open = np.maximum.accumulate(np.where(past_open, indices[:28], -1), axis=0)[-1]
        prev_observed = (np.arange(28, 28+HORIZON)[:, None] - prev_open)
        gap_left = indices[28:] - prev_promo
        gap_right = next_promo - indices[28:]
        x = [
            np.log1p(future), gap_left, gap_right, np.log1p(future).mean(axis=0),
            (future > 0).sum(axis=0), (past_plan[-7:] > 0).sum(axis=0),
            (past_plan > 0).sum(axis=0), past_open[-3:].sum(axis=0), past_open[-7:].sum(axis=0),
            past_open.sum(axis=0), prev_observed, self.data.ever_open[origin], self.data.age[origin],
            self.data.cluster, self.data.weekday[days, None], self.data.monthday[days, None],
            self.data.events[days, :, 0], self.data.events[days, :, 1],
        ]
        return np.column_stack([np.broadcast_to(col, (HORIZON, self.stores)).ravel() for col in x]).astype(np.float32)

    def fit(self, date):
        cut = self.t.dates[date]
        path = DIR / "availability" / self.version / (date + ".joblib")
        if path.exists():
            return joblib.load(path)
        starts = np.arange(cut-HORIZON, 89, -4)
        x, y = [], []
        for origin in starts:
            sl = slice(origin+1, origin+HORIZON+1)
            valid = self.valid[sl].ravel()
            x.append(self.features(origin)[valid])
            y.append(self.opened[sl].ravel()[valid])
        model = lgb.LGBMClassifier(n_estimators=140, learning_rate=.055, num_leaves=23,
                                  max_bin=63, min_child_samples=85, reg_lambda=9.,
                                  random_state=149, n_jobs=self.t.threads, verbosity=-1)
        model.fit(np.concatenate(x), np.concatenate(y))
        gate = model.booster_.predict(self.features(cut), num_threads=self.t.threads).reshape(HORIZON, self.stores)
        record = dict(model=model, date=date, probability=gate, rows=sum(len(arr) for arr in y),
                      latest_origin=str(self.data.dates[starts.max()].date()))
        save_checkpoint(path, record)
        return record


def run(tournament):
    availability = Availability(tournament)
    report = {}
    for date in (*DATES, tournament.production):
        model = availability.fit(date)
        probabilities = model["probability"].ravel()
        issue = date == tournament.production
        stats = dict(store_days_below_half=int((probabilities < .5).sum()), rows=model["rows"])
        if not issue:
            pred = tournament.fit(date, "global_light", CONFIGS["global_light"])
            gated = pred * np.repeat(probabilities, tournament.data.shape[1])
            actual = tournament.actual(date)
            valid = np.isfinite(actual.reshape(HORIZON, *tournament.data.shape)).any(axis=2).ravel()
            observed = availability.opened[tournament.dates[date]+1:tournament.dates[date]+HORIZON+1].ravel()
            stats.update(raw=rmsle(actual, pred), gated=rmsle(actual, gated),
                         brier=float(np.mean((probabilities[valid]-observed[valid])**2)),
                         true_closed=int((~observed[valid]).sum()))
        report[date] = stats
        print("Availability", date, stats, flush=True)
    json_write(DIR / "availability_evaluation.json", dict(windows=report, incorporated_in_submission=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    with threadpool_limits(limits=args.threads):
        run(Tournament(args.threads))


if __name__ == "__main__":
    main()
