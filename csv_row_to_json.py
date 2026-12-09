"""
Turn one row of a CSV file into the JSON input for the Analysis page / API.

    python csv_row_to_json.py <csv> <row>                      # row = 0-based data row
    python csv_row_to_json.py <csv> <row> --drop Timestamp Label
    python csv_row_to_json.py <csv> --label SSH-Bruteforce     # first row with that Label
    python csv_row_to_json.py <csv> <row> -o input.json

Output: {"features": {column: value, ...}} with columns in file order.
Non-finite numbers (inf, NaN) become 0, matching how the app cleans inputs.
The dropped label column (if any) is printed to stderr so you know the
expected answer without it being sent to the model.
"""
import argparse
import json
import math
import sys

import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("row", nargs="?", type=int, help="0-based data row (header excluded)")
    ap.add_argument("--label", help="pick the first row whose Label column equals this value")
    ap.add_argument("--label-column", default="Label")
    ap.add_argument("--drop", nargs="*", default=["Timestamp", "Label"],
                    help="columns to leave out (default: Timestamp Label)")
    ap.add_argument("-o", "--output", help="write to this file instead of stdout")
    args = ap.parse_args()

    if args.row is None and args.label is None:
        ap.error("give a row number or --label")

    if args.label is not None:
        row = None
        for chunk in pd.read_csv(args.csv, chunksize=50_000):
            hits = chunk[chunk[args.label_column] == args.label]
            if len(hits):
                row = hits.iloc[0]
                break
        if row is None:
            sys.exit(f"no row with {args.label_column} == {args.label!r}")
    else:
        frame = pd.read_csv(args.csv, skiprows=range(1, args.row + 1), nrows=1)
        if frame.empty:
            sys.exit(f"row {args.row} is past the end of the file")
        row = frame.iloc[0]

    if args.label_column in row.index:
        print(f"# {args.label_column}: {row[args.label_column]}", file=sys.stderr)

    features = {}
    for col, val in row.items():
        if col in args.drop:
            continue
        if hasattr(val, "item"):
            val = val.item()  # numpy scalar -> plain Python
        if isinstance(val, float) and not math.isfinite(val):
            val = 0
        features[col] = val

    text = json.dumps({"features": features}, indent=2, ensure_ascii=False)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(text + "\n")
        print(f"# wrote {len(features)} features to {args.output}", file=sys.stderr)
    else:
        print(text)


if __name__ == "__main__":
    main()
