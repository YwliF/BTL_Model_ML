"""Verify the local submission and write a self-contained tournament report."""

import argparse
from collections import Counter
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.availability_v25 import Availability
from src.demand_v25 import HORIZON, ROOT
from src.curve_v25 import Curves
from src.ensemble_v25 import Stack, read
from src.residual_v25 import TargetedStack
from src.tournament_v25 import DIR, HOLDOUT, Tournament, digest, json_write, local_optional_packages


def verify(tournament, lock, evaluation, manifest):
    if lock["version"] != tournament.version:
        raise ValueError("The exported file belongs to a different version")
    production = joblib.load(DIR / "production.joblib")
    rule = evaluation["residual_rule"]
    stack = TargetedStack(tournament, lock, rule) if rule else Stack(tournament, lock["finalists"])
    rebuilt = stack.forecast(tournament.production, lock["config"], production["training"], production["weights"])
    np.testing.assert_array_equal(rebuilt, production["forecast"])
    data = tournament.data
    day, store, family = data.keys(data.test)
    sales = np.expm1(rebuilt.reshape(HORIZON, *data.shape)[day-data.issue-1, store, family])
    expected = pd.Series(sales, index=data.test.id).loc[data.sample.id].to_numpy()
    path = ROOT / manifest["path"]
    csv = pd.read_csv(path)
    if digest(path) != manifest["sha256"] or list(csv) != ["id", "sales"] or not csv.id.equals(data.sample.id):
        raise ValueError("Invalid production hash, header or ID order")
    np.testing.assert_allclose(expected, csv.sales, rtol=1e-12, atol=5.1e-10)
    for row in manifest["history"]:
        if digest(ROOT / row["path"]) != row["sha256"]:
            raise ValueError(f"Historical submission changed: {row['path']}")
    return dict(rows=len(csv), file=manifest["path"], historical_csvs=len(manifest["history"]),
                file_sha256=manifest["sha256"],
                max_sales_roundtrip_delta=float(np.max(np.abs(expected - csv.sales))),
                checkpoint_replay_exact=True, historical_hashes_intact=True)


def registry(tournament):
    names = []
    records = []
    fit_directory = DIR / "fits" / tournament.version
    for path in sorted(fit_directory.rglob("*.joblib")):
        payload = joblib.load(path)
        meta = payload["meta"]
        records.append(dict(path=path.relative_to(DIR).as_posix(), **meta))
        names.extend(type(model).__name__ for model in payload["models"].values())
    residual = []
    if tournament.reference:
        from src.residual_v25 import Residual
        path = DIR / "residual" / Residual(tournament).version
        for file in sorted(path.rglob("*.joblib")):
            artifact = joblib.load(file)
            residual.append(dict(path=file.relative_to(DIR).as_posix(), date=artifact["date"],
                                 profile=artifact["profile"], rows=artifact["rows"], training=artifact["training"]))
            names.extend(type(model).__name__ for model in artifact["models"].values())
    curves = []
    for file in sorted((DIR / "curves" / Curves(tournament).version).rglob("*.joblib")):
        artifact = joblib.load(file)
        curves.append(dict(path=file.relative_to(DIR).as_posix(), date=artifact["date"], name=artifact["name"],
                           rows=artifact["rows"], config=artifact["config"], last_origin=artifact["last_origin"]))
        names.extend(type(model).__name__ for model in artifact["models"])
    datasets = sorted((DIR / "datasets" / tournament.version).glob("*.joblib"))
    availability = []
    for file in sorted((DIR / "availability" / Availability(tournament).version).glob("*.joblib")):
        artifact = joblib.load(file)
        availability.append(dict(path=file.relative_to(DIR).as_posix(), date=artifact["date"],
                                 rows=artifact["rows"], last_origin=artifact["latest_origin"]))
        names.append(type(artifact["model"]).__name__)
    return dict(version=tournament.version, fits=records, residual=residual, trajectories=curves,
                availability=availability, estimators=dict(Counter(names)),
                total_estimators=len(names),
                datasets=[path.relative_to(DIR).as_posix() for path in datasets])


def write_canvas(path, evaluation, qualification, advanced, screening, experiments, verification, availability):
    def fmt(value):
        return f"{value:.6f}"

    holdout = evaluation["holdout"]
    profiles = evaluation["error_contribution"]
    data = dict(
        candidate=holdout["candidate"],
        incumbent=holdout["reference"],
        latest=evaluation["all_folds"][HOLDOUT[-1]]["candidate"],
        historical=holdout.get("v18_historical"),
        decision=evaluation["recommend"],
        count=experiments["total_estimators"],
        fits=len(experiments["fits"]),
        datasets=len(experiments["datasets"]),
        csvs=verification["historical_csvs"],
        dates=list(HOLDOUT),
        currentTrend=[evaluation["all_folds"][d]["candidate"] for d in HOLDOUT],
        incumbentTrend=[evaluation["all_folds"][d]["reference"] for d in HOLDOUT],
        standings=[[r["name"], fmt(r["rmsle"]), fmt(r["blend_rmsle"]) if r["blend_rmsle"] is not None else "—"]
                   for r in advanced["ranking"]],
        screen=[[name, fmt(np.sqrt(np.mean([r["rmsle"]**2 for r in screening["folds"] if r["name"] == name])))]
                for name in screening["ranking"]],
        rounds=[[r["name"], fmt(r["rmsle"]), fmt(r["blend_rmsle"]) if r["blend_rmsle"] is not None else "—"]
                for r in qualification["round2"]],
        folds=[[date, fmt(row["reference"]), fmt(row["candidate"]),
                fmt(row["v18_historical"]) if "v18_historical" in row else "—"]
               for date, row in evaluation["all_folds"].items()],
        families=[[row["group"], f"{100*row['share']:.2f}%", f"{row['delta_squared_log_error']:+.2f}"]
                  for row in profiles["family"][:12]],
        availability=[[d, fmt(row["raw"]), fmt(row["gated"]), row["true_closed"]]
                      for d, row in availability.items() if "gated" in row],
    )
    inline = json.dumps(data, ensure_ascii=False, indent=2)
    body = r'''
import { CollapsibleSection, Grid, H1, H2, LineChart, Stack, Stat, Table, Text } from "cursor/canvas";

const results = __RESULTS__;

export default function StoreSalesTournament() {
  const number = (x: number) => x.toFixed(6);
  const validationRows = ["Mốc chốt", "Tham chiếu", "v25", "v18"];
  const rankColumns = ["Mô hình", "Độc lập", "Pha tham chiếu"];
  return (
    <Stack gap={20}>
      <Stack gap={6}>
        <H1>Kiểm định Store Sales v25</H1>
        <Text>Validation walk-forward 16 ngày · 54 cửa hàng · 33 ngành hàng</Text>
        <Text>{results.decision ? "Ứng viên đạt điều kiện nội bộ." : "Giữ bản chuẩn v15. CSV v25 dành cho nghiên cứu."}</Text>
      </Stack>
      <Grid columns={3} gap={12}>
        <Stat label="v25 · bốn kỳ" value={number(results.candidate)} />
        <Stat label="Tham chiếu · bốn kỳ" value={number(results.incumbent)} />
        <Stat label="v25 · kỳ cuối" value={number(results.latest)} />
      </Grid>
      <Stack gap={8}>
        <H2>RMSLE theo ngày chốt</H2>
        <LineChart categories={results.dates} series={[
          {name: "Tham chiếu", data: results.incumbentTrend, tone: "neutral"},
          {name: "v25", data: results.currentTrend, tone: "info"}
        ]} beginAtZero={false} height={210} />
        <Text>Trục ngang là ngày chốt. Trục dọc là RMSLE trong 16 ngày tiếp theo.</Text>
        <Text>CSV Store Sales · 2017-06-13 đến 2017-08-15. Điểm Kaggle tham chiếu trong nhật ký là 0,39616.</Text>
        <Table headers={validationRows} rows={results.folds} />
      </Stack>
      <Stack gap={8}>
        <H2>Ngành hàng đóng góp nhiều sai số nhất</H2>
        <Table headers={["Ngành hàng", "Tỷ trọng sai số log bình phương", "Δ so với tham chiếu"]} rows={results.families} />
        <Text>Chênh lệch âm tương ứng với sai số thấp hơn trên bốn kỳ kiểm định.</Text>
      </Stack>
      <CollapsibleSection title="Xếp hạng các vòng huấn luyện">
        <Stack gap={12}>
          <Text>{results.count} estimator · {results.fits} lượt fit trực tiếp · {results.datasets} ma trận dữ liệu</Text>
          <H2>Sàng lọc</H2>
          <Table headers={["Mô hình", "RMSLE gộp"]} rows={results.screen} />
          <H2>Qualification</H2>
          <Table headers={rankColumns} rows={results.rounds} />
          <H2>Tinh chỉnh và nhiều seed</H2>
          <Table headers={rankColumns} rows={results.standings} />
        </Stack>
      </CollapsibleSection>
      {results.availability.length > 0 && (
        <CollapsibleSection title="Kiểm tra mô hình dự báo trạng thái cửa hàng">
          <Table headers={["Ngày chốt", "RMSLE trực tiếp", "RMSLE có xác suất mở cửa", "Ngày-cửa hàng đóng"]}
                 rows={results.availability} />
        </CollapsibleSection>
      )}
      <Text>Đã tái tạo dự báo từ checkpoint và đối chiếu với {results.csvs} CSV lịch sử.</Text>
    </Stack>
  );
}
'''.lstrip()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body.replace("__RESULTS__", inline), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--canvas", type=Path, default=ROOT / "reports" / "store-sales-v25.canvas.tsx")
    args = parser.parse_args()
    local_optional_packages()
    with threadpool_limits(limits=args.threads):
        tournament = Tournament(args.threads)
        lock, evaluation, manifest, qualification, advanced, screening = [
            read(DIR / (name + ".json")) for name in ("locked_selection", "evaluation", "submission_manifest",
                                                      "qualification", "advanced", "screening")
        ]
        verified = verify(tournament, lock, evaluation, manifest)
        experiments = registry(tournament)
        json_write(DIR / "verification.json", verified)
        json_write(DIR / "experiment_registry.json", experiments)
        gate = DIR / "availability_evaluation.json"
        availability = read(gate)["windows"] if gate.exists() else {}
        write_canvas(args.canvas, evaluation, qualification, advanced, screening, experiments, verified, availability)
        print(f"Verified {verified['rows']:,} predictions; {experiments['total_estimators']} fitted estimators", flush=True)


if __name__ == "__main__":
    main()
