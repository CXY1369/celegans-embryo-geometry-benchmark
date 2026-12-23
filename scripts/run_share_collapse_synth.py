#!/usr/bin/env python3
"""Run one fixed development or formal synthetic share-collapse batch."""

import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode in ("dev1", "dev2", "step2"):
        modes.add_parser(mode)
    modes.add_parser("step1").add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    from embryo4d.external.share_collapse_synth import run

    print(run(args.mode, workers=getattr(args, "workers", 1)), flush=True)


if __name__ == "__main__":
    main()
