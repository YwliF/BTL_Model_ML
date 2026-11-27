"""Causal forecasting-origin features for the 16-day Store Sales tournament."""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
HORIZON = 16
INPUTS = ("train", "test", "stores", "transactions", "oil", "holidays_events", "sample_submission")


def trailing(values, width):
    """Trailing observed-day mean, ignoring dates without an observation."""
    valid = np.isfinite(values)
    prefix = np.cumsum(np.where(valid, values, 0), axis=0, dtype=np.float64)
    count = np.cumsum(valid, axis=0, dtype=np.int32)
    prefix[width:] -= prefix[:-width].copy()
    count[width:] -= count[:-width].copy()
    return np.divide(prefix, np.maximum(count, 1)).astype(np.float32)


def mean(values, axis=0):
    valid = np.isfinite(values)
    return np.nansum(values, axis=axis) / np.maximum(valid.sum(axis=axis), 1)


class Demand:
    def __init__(self, directory=ROOT / "data"):
        train = pd.read_csv(directory / "train.csv", dtype={"sales": "float32", "onpromotion": "int16"})
        self.test = pd.read_csv(directory / "test.csv")
        self.sample = pd.read_csv(directory / "sample_submission.csv")
        self.dates = pd.date_range(train.date.min(), self.test.date.max())
        self.stores = pd.read_csv(directory / "stores.csv").sort_values("store_nbr").reset_index(drop=True)
        self.families = pd.Index(sorted(self.test.family.unique()))
        self.cluster = pd.factorize(self.stores.cluster, sort=True)[0]
        self.shape = (len(self.stores), len(self.families))
        self.sales = np.full((len(self.dates), *self.shape), np.nan, dtype=np.float32)
        self.promo = np.zeros_like(self.sales)
        self.sales[self.keys(train)] = train.sales
        self.promo[self.keys(train)] = train.onpromotion
        self.promo[self.keys(self.test)] = self.test.onpromotion
        self.issue = self.dates.get_loc(train.date.max())
        del train

        traffic = pd.read_csv(directory / "transactions.csv")
        self.traffic = np.full(self.sales.shape[:2], np.nan, dtype=np.float32)
        self.traffic[self.dates.get_indexer(pd.to_datetime(traffic.date)),
                     pd.Index(self.stores.store_nbr).get_indexer(traffic.store_nbr)] = traffic.transactions
        self.oil = (pd.read_csv(directory / "oil.csv", index_col="date", parse_dates=["date"])
                    .reindex(self.dates).ffill()
                    .dcoilwtico.to_numpy(np.float32))
        self.events = self.calendar(pd.read_csv(directory / "holidays_events.csv"))
        self.weekday = self.dates.dayofweek.to_numpy()
        self.monthday = self.dates.day.to_numpy()
        self.payday = np.minimum(abs(self.monthday - 15), self.dates.days_in_month.to_numpy() - self.monthday)
        self.angle = np.asarray(self.dates.dayofyear, dtype=np.float32) * (2 * np.pi / 365.25)
        day_indices = np.arange(1, len(self.dates) + 1)[:, None]
        opened = np.isfinite(self.traffic) | np.any(self.sales > 0, axis=2)
        self.ever_open = np.maximum.accumulate(opened, axis=0)
        self.age = (day_indices - np.minimum.accumulate(np.where(opened, day_indices, len(self.dates)), axis=0)).clip(0)
        # Retain all observed zero labels. Exclude structural closure days from the anchor.
        self.log = np.log1p(self.sales)
        self.observed = np.where(opened[..., None], self.log, np.nan)
        self.plan = np.log1p(self.promo)
        self.activity = np.where(np.isfinite(self.observed), self.observed > 0, np.nan).astype(np.float32)
        self.recent = {w: trailing(self.observed, w) for w in (7, 28, 91, 182)}
        self.rates = {w: trailing(self.activity, w) for w in (28, 91, 182)}
        self.past_promo = {w: trailing(self.plan, w) for w in (28, 91)}
        self.variation = np.sqrt((trailing(self.observed ** 2, 91) - self.recent[91] ** 2).clip(0))
        self.log_traffic = np.log1p(self.traffic)
        self.traffic_level = trailing(self.log_traffic, 28)
        family = np.log1p(np.nansum(self.sales, axis=1))
        store = np.log1p(np.nansum(self.sales, axis=2))
        self.family_level = {w: trailing(family, w) for w in (7, 28, 91)}
        self.store_level = {w: trailing(store, w) for w in (7, 28, 91)}
        self.share = trailing(self.observed - store[..., None], 28)
        self.promo_effect = (trailing(np.where(self.promo > 0, self.observed, np.nan), 182)
                             - trailing(np.where(self.promo == 0, self.observed, np.nan), 182))
        self.promo_effect = np.where(
            trailing(np.where(opened[..., None], self.promo > 0, np.nan), 182) > .035,
            self.promo_effect.clip(-2, 3), 0,
        )

    def keys(self, rows):
        return (self.dates.get_indexer(pd.to_datetime(rows.date)),
                pd.Index(self.stores.store_nbr).get_indexer(rows.store_nbr),
                self.families.get_indexer(rows.family))

    def calendar(self, holidays):
        events = np.zeros((len(self.dates), len(self.stores), 4), dtype=np.float32)
        for event in holidays.itertuples(index=False):
            date = pd.Timestamp(event.date)
            if date not in self.dates or event.transferred:
                continue
            use = np.ones(len(self.stores), dtype=bool)
            if event.locale == "Local":
                use = self.stores.city.to_numpy() == event.locale_name
            elif event.locale == "Regional":
                use = self.stores.state.to_numpy() == event.locale_name
            kind = {"Work Day": 1, "Event": 2, "Additional": 3}.get(event.type, 0)
            events[self.dates.get_loc(date), use, kind] = 1
        return events

    def coordinates(self, origin, rows):
        h, store, family = np.unravel_index(rows, (HORIZON, *self.shape))
        return origin + 1 + h, store, family

    def traffic_features(self, origin, days, store):
        h = days - origin
        anchor_days = days - 7 * ((h + 6) // 7)
        lags = anchor_days[:, None] - 7 * np.arange(5)[None]
        traffic = self.log_traffic[lags, store[:, None]]
        anchor = (mean(traffic, axis=1) * .65 + self.traffic_level[origin, store] * .35)
        prior = days - 364
        prior_level = self.traffic_level[origin - 364, store]
        date = self.dates[days]
        features = [
            store, self.cluster[store], h, self.weekday[days], self.monthday[days], self.payday[days],
            np.sin(self.angle[days]), np.cos(self.angle[days]), date.month.to_numpy(), self.age[origin, store],
            anchor, self.traffic_level[origin, store], traffic[:, 0], traffic[:, 1], traffic[:, 2],
            self.log_traffic[prior, store] - prior_level, self.oil[origin] + np.zeros_like(anchor),
            self.events[days, store, 0], self.events[days, store, 1], self.events[days, store, 2],
            self.events[days - 1, store, 0], self.events[np.minimum(days + 1, len(self.dates)-1), store, 0],
            (self.monthday[days] == 25) & (date.month == 12),
        ]
        return np.column_stack(features).astype(np.float32), anchor

    def features(self, origin, rows):
        days, store, family = self.coordinates(origin, rows)
        h = days - origin
        past_end = days - 7 * ((h + 6) // 7)
        lag_dates = past_end[:, None] - 7 * np.arange(8)[None]
        lag = self.observed[lag_dates, store[:, None], family[:, None]]
        lag_promo = self.plan[lag_dates, store[:, None], family[:, None]]
        promo = self.plan[days, store, family]
        recent = self.recent[28][origin, store, family]
        rate = self.rates[91][origin, store, family]
        weights = np.exp2(-np.arange(8) / 3) * (.25 + np.exp(-.9 * abs(lag_promo - promo[:, None])))
        anchor = (np.nansum(lag * weights, axis=1) + 1.35 * recent) / (
            np.sum(weights * np.isfinite(lag), axis=1) + 1.35)
        weight_promo = np.sum(lag_promo * weights, axis=1) / np.sum(weights, axis=1)
        anchor = (anchor + .30 * self.promo_effect[origin, store, family] *
                  (promo - weight_promo).clip(-2, 2) / (1 + weight_promo)).clip(0)
        prior = days - 364
        prior2 = days - 728
        observed2 = np.where(prior2 >= 0, self.observed[prior2.clip(0), store, family], np.nan)
        recent2 = self.recent[28][max(0, origin - 728), store, family]
        tf, traffic_anchor = self.traffic_features(origin, days, store)
        promo_block = self.plan[origin + 1:origin + HORIZON + 1]
        block_mean = promo_block.mean(axis=0)
        network_promo = promo_block.mean(axis=1)
        store_promo = promo_block.mean(axis=2)
        cluster_promo = np.stack([promo_block[:, self.cluster == c].mean(axis=1)
                                  for c in range(max(self.cluster) + 1)], axis=1)
        previous_day = np.maximum(days - 1, 0)
        following_day = np.minimum(days + 1, origin + HORIZON)
        x = [
            anchor, rate, recent, self.variation[origin, store, family], promo,
            h, store, family, self.cluster[store], self.weekday[days], self.monthday[days], self.payday[days],
            np.sin(self.angle[days]), np.cos(self.angle[days]), self.age[origin, store],
            self.rates[28][origin, store, family], self.rates[182][origin, store, family],
            self.recent[7][origin, store, family] - recent, self.recent[91][origin, store, family] - recent,
            self.recent[182][origin, store, family] - recent,
            self.past_promo[28][origin, store, family], self.past_promo[91][origin, store, family],
            self.promo_effect[origin, store, family], promo - weight_promo,
            self.plan[previous_day, store, family], self.plan[following_day, store, family],
            block_mean[store, family], network_promo[h - 1, family], store_promo[h - 1, store],
            cluster_promo[h - 1, self.cluster[store], family],
            mean(lag, axis=1) - recent, lag[:, 0] - recent, lag[:, 1] - recent, lag[:, 2] - recent,
            self.observed[origin, store, family] - recent, self.observed[origin - 1, store, family] - recent,
            self.observed[origin - 2, store, family] - recent, self.observed[origin - 6, store, family] - recent,
            self.observed[prior, store, family] - self.recent[28][origin - 364, store, family],
            observed2 - recent2, self.plan[prior, store, family], traffic_anchor,
            self.traffic_level[origin, store], self.share[origin, store, family],
            self.family_level[28][origin, family], self.store_level[28][origin, store],
            self.family_level[7][origin, family] - self.family_level[28][origin, family],
            self.family_level[28][origin, family] - self.family_level[91][origin, family],
            self.store_level[7][origin, store] - self.store_level[28][origin, store],
            self.store_level[28][origin, store] - self.store_level[91][origin, store],
            *tf[:, 16:].T,
        ]
        return np.column_stack(x).astype(np.float32)

    def target(self, origin, rows):
        return self.log[self.coordinates(origin, rows)]

    def seasonal(self, origin, rows):
        return self.features(origin, rows)[:, 0]
