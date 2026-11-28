"""Check the public release and recalculate selected manuscript values."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def require(condition, label):
    if not condition:
        raise ValueError(label)


def close(actual, expected, label, tolerance=1e-10):
    require(math.isclose(float(actual), expected, abs_tol=tolerance, rel_tol=0),
            f"{label}: observed {actual}, expected {expected}")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(study, sheet):
    with (ROOT / "results" / study / f"{sheet}.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def one(rows, **matching):
    selected = [row for row in rows if all(row[key] == str(value) for key, value in matching.items())]
    require(len(selected) == 1, f"Expected one row for {matching}, got {len(selected)}")
    return selected[0]


def verify_checksums(full_release):
    sources = json.loads((ROOT / "results/provenance.json").read_text(encoding="utf-8"))
    for record in sources:
        path = ROOT / record["file"]
        require(sha(path) == record["sha256"], f"Aggregate SHA-256 mismatch: {path.name}")
        with path.open(encoding="utf-8", newline="") as handle:
            count = sum(1 for _ in csv.reader(handle)) - 1
        require(count == record["rows"], f"Aggregate row count mismatch: {path.name}")
    if full_release:
        for line in (ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
            digest, name = line.split("  ", 1)
            require(sha(ROOT / name) == digest, f"Release SHA-256 mismatch: {name}")
    return len(sources)


def check_r1():
    flow = {row["step"]: int(row["n"]) for row in table("R1", "T01")}
    require(163_044 in flow.values(), "BRFSS study count")
    ratios = table("R1", "T03")
    for outcome, expected in [("fall", 1.785), ("injury_fall", 2.370)]:
        row = one(ratios, outcome=outcome, model=3, measure="PR", term="walk_difficulty")
        close(math.exp(float(row["beta"])), float(row["effect"]), outcome)
        close(round(float(row["effect"]), 3), expected, f"Walking difficulty PR: {outcome}")
    return "R1  BRFSS n=163,044; walking-difficulty PRs 1.785 and 2.370."


def check_r2():
    counts = sum(int(row["primary"]) for row in table("R2", "T01"))
    require(counts == 30681, "NEISS primary candidate count")
    rows = table("R2", "T06")
    passes = {"original_free_generation": 849, "free_matched": 974, "constrained": 1200, "evidence": 1200}
    for method, successes in passes.items():
        row = one(rows, method=method)
        require(row["n_matched"] == "1200", f"Matched n: {method}")
        close(row["schema_pass_rate"], successes / 1200, f"Schema pass: {method}")
    return "R2  NEISS 30,681 primary candidates; 1,200 matched narratives."


def check_r3():
    rows = sorted(table("R3", "S01"), key=lambda row: float(row["MAE"]), reverse=True)
    require(len(rows) == 2 and all(row["test_year"] == "2025" for row in rows), "NYC split")
    base, weather = (float(row["MAE"]) for row in rows)
    close(round(base, 2), 6.41, "NYC baseline MAE")
    close(round(weather, 2), 4.01, "NYC weather MAE")
    return f"R3  All-age NYC 2025 MAE {base:.2f} to {weather:.2f} ({(base-weather)/base:.1%} lower)."


def check_r4():
    rows = table("R4", "T02")
    for outcome, expected in [("any_fall", .7065), ("recurrent_fall", .7656), ("injurious_fall", .7490)]:
        row = one(rows, population="age65plus", outcome=outcome, feature_set="extended28", variant="Raw")
        close(row["AUROC"], expected, f"US 28-input AUROC: {outcome}", tolerance=.000055)
    return "R4  State-held-out 28-input AUROC: 0.7065, 0.7656 and 0.7490."


def check_r5():
    summary = table("R5", "T01")
    matrix = table("R5", "T04")
    acute = {"urgent_medical", "stop_assess"}
    for version, expected in [("Raw model", (247, 17, 14)), ("Final system", (269, 30, 28))]:
        entries = [row for row in matrix if row["dataset"] == "main" and row["system"] == "Full agent" and row["version"] == version]
        total = sum(int(row["n"]) for row in entries)
        acute_total = sum(int(row["n"]) for row in entries if row["expected"] in acute)
        exact = sum(int(row["n"]) for row in entries if row["expected"] == row["predicted"])
        acute_detected = sum(int(row["n"]) for row in entries if row["expected"] in acute and row["predicted"] in acute)
        acute_exact = sum(int(row["n"]) for row in entries if row["expected"] in acute and row["expected"] == row["predicted"])
        require((total, acute_total) == (300, 30), f"R5 totals: {version}")
        require((exact, acute_detected, acute_exact) == expected, f"R5 counts: {version}")
        row = one(summary, dataset="main", system="Full agent", version=version)
        close(row["exact_action_match"], exact / total, f"R5 exact action: {version}")
    close(row["citation_response_coverage"], 9/300, "R5 recognizable citation-ID coverage")
    return "R5  Exact agreement 247/300 to 269/300; acute detection 17/30 to 30/30."


def check_r6():
    model_rows = table("R6", "T02")
    alloc_rows = table("R6", "T04")
    capture = {}
    for model, expected in [("Frozen12_original", .6339), ("Nested_selected", .6968)]:
        row = one(model_rows, model=model)
        close(round(float(row["AUROC"]), 4), expected, f"CHARLS AUROC: {model}")
        row = one(alloc_rows, model=model, nominal_selected_fraction=.2)
        require((row["n"], row["events"], row["people_selected"]) == ("6119", "1365", "1224"), f"R6 population: {model}")
        cases = float(row["expected_events_selected"])
        capture[model] = cases / int(row["events"])
        close(row["case_capture"], capture[model], f"R6 case capture: {model}")
        close(row["PPV"], cases / int(row["people_selected"]), f"R6 PPV: {model}")
    delta = capture["Nested_selected"] - capture["Frozen12_original"]
    row = one(table("R6", "T06"), selected_fraction=.2)
    close(row["delta_case_capture"], delta, "R6 paired change at 20% capacity")
    close(round(delta * 100, 2), 6.76, "R6 paired change in percentage points")
    return "R6  At 20% capacity, case coverage 31.33% to 38.10%; difference +6.76 percentage points."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", action="store_true", help="Also verify hashes for all original release files.")
    args = parser.parse_args()
    print(f"Verified {verify_checksums(args.release)} aggregate tables.")
    for check in [check_r1, check_r2, check_r3, check_r4, check_r5, check_r6]:
        print(check())


if __name__ == "__main__":
    main()
