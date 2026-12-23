"""Build the harmonized tables for the H1 open embryos."""

import argparse
import csv
from pathlib import Path

from embryo4d.io.harmonized import build_all


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    build = commands.add_parser("build", help="export the open embryos")
    build.add_argument("--out", type=Path, default=Path("data/derived/harmonized"))
    args = parser.parse_args()

    manifest = build_all(args.out)
    print("source\tembryos\trows")
    for source, counts in manifest["sources"].items():
        print(f"{source}\t{counts['embryos']}\t{counts['rows']}")

    exceptions = {"False": [], "": []}
    with (args.out / "qc.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            status = row["chirality_ok"]
            if status in exceptions:
                exceptions[status].append(f"{row['source']}/{row['embryo']}")
    for status, embryos in exceptions.items():
        print(f"chirality_ok={status or 'missing'}: {', '.join(embryos) or 'none'}")


if __name__ == "__main__":
    main()
