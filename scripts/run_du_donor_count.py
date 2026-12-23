"""Run the Du donor count diagnostic."""

import argparse
from datetime import UTC, datetime
import os
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    dev = modes.add_parser("dev")
    dev.add_argument("--limit", required=True, type=int, choices=range(1, 12))
    formal = modes.add_parser("run")
    for mode in (dev, formal):
        mode.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    # Set thread limits before importing the scientific Python stack.
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = "1"
    from embryo4d.external import du_donor_count as diagnostic

    start = perf_counter()
    if args.mode == "dev":
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
        path = diagnostic.run(out_dir=diagnostic.DEV_DIR / stamp, limit=args.limit, workers=args.workers)
    else:
        path = diagnostic.run(workers=args.workers)
    print(f"{perf_counter() - start:.6f} s  {path}")


if __name__ == "__main__":
    main()
