"""Build the no-record NOAA state-month input for the climate comparison."""
import argparse
import os
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ELEMENTS = {"tmpc": "tmpcst", "pcpn": "pcpnst", "tmax": "tmaxst", "tmin": "tminst"}


def statewide(source, element):
    with source.open(encoding="latin-1") as handle:
        for line in handle:
            key, *values = line.split()
            state, year = int(key[:3]), int(key[-4:])
            if not (1 <= state <= 50 and 2018 <= year <= 2026):
                continue
            if len(values) != 12:
                raise ValueError(f"{source.name}: {key} requires 12 monthly values")
            for month, item in enumerate(values, start=1):
                value = float(item)
                yield f"{state:03d}", year, month, element, value if value >= -50 else float("nan")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory containing the four NOAA nClimDiv statewide files")
    parser.add_argument("--vintage", default="20261006")
    parser.add_argument("--output", type=Path,
                        default=Path(os.environ.get("STEADYSTEP_US_DATA", HERE.parent / "data-local/us"))
                        / "processed/climdiv_state_month.parquet")
    args = parser.parse_args()
    records = (
        row
        for element, prefix in ELEMENTS.items()
        for row in statewide(args.directory / f"climdiv-{prefix}-v1.0.0-{args.vintage}", element)
    )
    climate = pd.DataFrame(records, columns=["climdiv_state_code", "year", "month", "element", "value"])
    crosswalk = pd.read_csv(HERE / "climdiv_state_code_to_fips.csv", dtype=str)
    crosswalk["state_fips"] = crosswalk["state_fips"].str.zfill(2)
    climate = climate.merge(crosswalk, on="climdiv_state_code", how="left", validate="many_to_one")
    index = ["state_fips", "year", "month", "climdiv_name"]
    wide = climate.pivot_table(index=index, columns="element", values="value").reset_index()
    if wide.empty:
        raise ValueError("No state-month data")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    wide.to_parquet(args.output, index=False)
    print(f"Wrote {len(wide):,} state-month rows to {args.output}")


if __name__ == "__main__":
    main()
