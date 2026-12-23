#!/usr/bin/env python3
"""Run the five Stage A default-path comparisons against df0bccf."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch


BASELINE = "df0bccfcf626768e72642d93d602fba8584d8f9f"
HISTORY = Path("runs/run_m2_migration_e/20261201_152612_df0bccf")
C56_WEIGHTS = Path("runs/run_m2_migration_e/weights_20261201_152612")
C50_WEIGHTS = Path("runs/run_m2_probe_v2/weights_20261127_230000")
ROLLOUT_SEED = 20261202
CHECKS = ("c56_block1", "c56_fit", "c50_inner", "c50_fit", "c53_fit")
SCRIPT = Path(__file__).resolve()


class Mismatch(RuntimeError):
    """The first differing field or array in an A2 comparison."""


def _write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _json_sha256(payload):
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _assert_json_equal(old, new, label):
    if type(old) is not type(new):
        raise Mismatch(f"{label}: {type(old).__name__} != {type(new).__name__}")
    if isinstance(old, dict):
        if old.keys() != new.keys():
            raise Mismatch(f"{label}: missing {set(old) - set(new)!r}, added {set(new) - set(old)!r}")
        for key in old:
            _assert_json_equal(old[key], new[key], f"{label}.{key}")
    elif isinstance(old, list):
        if len(old) != len(new):
            raise Mismatch(f"{label}: {len(old)} != {len(new)} items")
        for index, (left, right) in enumerate(zip(old, new, strict=True)):
            _assert_json_equal(left, right, f"{label}[{index}]")
    elif isinstance(old, float):
        if struct.pack(">d", old) != struct.pack(">d", new):
            raise Mismatch(f"{label}: {old.hex()} != {new.hex()}")
    elif old != new:
        raise Mismatch(f"{label}: {old!r} != {new!r}")


def _assert_array_equal(old, new, label):
    if old.dtype != new.dtype or old.shape != new.shape:
        raise Mismatch(f"{label}: dtype or shape changed from {old.dtype} {old.shape} to {new.dtype} {new.shape}")
    if old.tobytes() != new.tobytes():
        raise Mismatch(f"{label}: array bytes differ")


def _assert_tensor_equal(old, new, label):
    import torch

    if old.dtype != new.dtype or not torch.equal(old, new):
        raise Mismatch(f"{label}: dtype or torch.equal comparison failed")
    if not torch.equal(old.reshape(-1).view(torch.uint8), new.reshape(-1).view(torch.uint8)):
        raise Mismatch(f"{label}: tensor bytes differ")


@contextmanager
def _record_numpy_generators():
    import numpy as np

    original = np.random.default_rng
    streams = []

    def record(seed=None):
        caller = sys._getframe(1)
        rng = original(seed)
        streams.append({
            "caller": f"{caller.f_globals['__name__']}.{caller.f_code.co_qualname}",
            "seed": int(seed) if isinstance(seed, (int, np.integer)) else repr(seed),
            "generator": rng,
        })
        return rng

    with patch.object(np.random, "default_rng", record):
        yield streams


def _eval_case(case, path, root, data, provenance, probe):
    from embryo4d.eval.constants import make_sample_seeds
    from embryo4d.eval.harness_m2 import evaluate, m1_baseline_specs

    if case == "c56_block1":
        ediv = _read_json(root / HISTORY / "manifest.json")["params"]["ediv_c"]
        specs = probe._e_block_specs(data, "c56", 1, root / C56_WEIGHTS, root / C50_WEIGHTS, ediv)
    else:
        ediv = _read_json(root / C50_WEIGHTS / "div_C2_c50.json")["epochs"]
        registered = probe._block_specs(data, "c50", 1, root / C50_WEIGHTS, 150, ediv)
        specs = [spec for spec in registered if spec.name in {"L0", "M2_C2_c50_b1"}]
    reference = next(spec for spec in m1_baseline_specs() if spec.name == "R")
    provenance["specs"] = [
        {
            "name": spec.name,
            "kwargs": spec.kwargs,
            "fit_mode": spec.fit_mode,
            "scoring": spec.scoring,
            "weight_seeds": {
                kind: _read_json(Path(spec.kwargs[f"{kind}_weights"]).with_suffix(".json"))["seed"]
                for kind in ("division", "migration")
                if spec.kwargs.get(f"{kind}_weights")
            },
            "seed_index": spec.seed_index,
            "sample_seeds": make_sample_seeds(
                data.seeds["sampling_base"], 0, spec.seed_index,
                len(provenance["train_embryos"]) if spec.M is None else spec.M,
            ),
        }
        for spec in (reference, *specs)
    ]
    _write_json(path / "provenance.json", provenance)
    started = time.perf_counter()
    evaluated = evaluate(specs, split_kind="inner", frame="centered", data=data, folds=[0], max_workers=1)
    _write_json(path / "timing.json", {"evaluation_seconds": time.perf_counter() - started})
    _write_json(path / "evaluation.json", evaluated)
    _assert_json_equal(
        [[u["fold_id"], u["train_embryos"], u["eval_embryos"]] for u in evaluated["units"]],
        [[0, provenance["train_embryos"], provenance["v0_embryos"]]],
        "evaluated_units",
    )


def _fit_case(case, path, data, provenance, probe):
    import numpy as np
    import torch
    from embryo4d.eval.harness_m2 import build_unit_train_tables
    from embryo4d.models.generator import M2Generator

    train_embryos = provenance["train_embryos"]
    train, _ = build_unit_train_tables(
        data.traj_df, data.cells_df, data.events_df, train_embryos, 0, "centered",
        data.seeds["b1_anonymization_base"],
    )
    kwargs = {
        "group": "C2", "division": "m2", "migration": "m2", "fold_id": 0, "all_embryos": data.embryos,
        "epochs_div": 1, "epochs_mig": 1, **probe.variant_config(case.removesuffix("_fit")),
    }
    gen = M2Generator(**kwargs)
    provenance["generator_kwargs"] = kwargs
    _write_json(path / "provenance.json", provenance)

    started = time.perf_counter()
    with _record_numpy_generators() as streams:
        gen.fit(train, probe._registration(data, train_embryos), mode="B2", frame="centered")
    fit_seconds = time.perf_counter() - started
    _write_json(path / "rng_exit.json", [
        {"caller": s["caller"], "seed": s["seed"], "state": s["generator"].bit_generator.state}
        for s in streams
    ])
    fit = gen.repulsion_fit_result
    repulsion = None if fit is None else fit.to_json()
    timing = {"fit_seconds": fit_seconds}
    if repulsion is not None:
        # RepulsionFit defines wall time as compare=False and excludes it from metadata().
        timing["repulsion_boot_seconds"] = repulsion.pop("boot_seconds")
    _write_json(path / "timing.json", timing)
    _write_json(path / "repulsion.json", repulsion)
    torch.save({
        "division": gen.division_op.net.state_dict(),
        "migration": gen.migration_op.net.state_dict(),
        "torch_rng_exit": {"state": torch.get_rng_state()},
    }, path / "state_dict.pt")
    np.savez(
        path / "training_arrays.npz",
        sigma_z=gen.migration_op.sigma_z,
        division_loss_curve=np.asarray(gen.division_loss_curve),
        migration_loss_curve=np.asarray(gen.migration_loss_curve),
    )
    if len(gen.division_loss_curve) != 1 or len(gen.migration_loss_curve) != 1:
        raise RuntimeError(f"{case} did not retain exactly one loss per training operator")
    if (fit is not None) != (case == "c56_fit"):
        raise RuntimeError(f"{case} unexpectedly {'produced' if fit is not None else 'omitted'} a U14 fit")
    if case == "c50_fit":
        embryo = provenance["v0_embryos"][0]
        started = time.perf_counter()
        frames = gen.rollout_trajectory(probe._e_test_inputs(data, embryo), seed=ROLLOUT_SEED)
        timing["rollout_seconds"] = time.perf_counter() - started
        _write_json(path / "timing.json", timing)
        _write_json(path / "trajectory.json", {
            "embryo": embryo,
            "seed": ROLLOUT_SEED,
            "migration_seed": int(np.random.SeedSequence([ROLLOUT_SEED, 1]).generate_state(1)[0]),
            "frames": [{"grid": f.frame, "t_min": f.t_min, "keys": list(f.attrs.keys)} for f in frames],
        })
        np.savez(path / "trajectory_positions.npz", **{str(i): f.pos for i, f in enumerate(frames)})


def _worker(case, path, root):
    import embryo4d
    import numpy as np
    import pandas as pd
    import run_m2_probe_v2 as probe
    import scipy
    import torch
    from embryo4d.eval.harness_m2 import M2_INNER_SPLIT_SEED, load_harness_data
    from embryo4d.manifest import sha256_file

    tree = Path.cwd()
    if Path(embryo4d.__file__).resolve().parent != tree / "src/embryo4d":
        raise RuntimeError(f"worker imported embryo4d outside {tree}: {embryo4d.__file__}")
    if Path(probe.__file__).resolve().parent != tree / "scripts":
        raise RuntimeError(f"worker imported probe outside {tree}: {probe.__file__}")
    torch.set_num_threads(1)
    started = time.perf_counter()
    data = load_harness_data()
    load_seconds = time.perf_counter() - started
    train_embryos, v0_embryos = probe._inner_train_v0_embryos(data)
    if "Sample04" in train_embryos or "Sample04" in v0_embryos:
        raise RuntimeError("Sample04 cannot be fitted or scored in A2")
    provenance = {
        "tree": str(tree),
        "package": str(embryo4d.__file__),
        "probe": str(probe.__file__),
        "python": sys.version,
        "platform": platform.platform(),
        "versions": {"numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__, "torch": torch.__version__},
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "inputs": [
            {"name": p.name, "path": str(p.resolve()), "sha256": sha256_file(p)} for p in data.input_paths
        ],
        "r_s": data.rs_tables,
        "r_s_sha256": _json_sha256(data.rs_tables),
        "evaluation_frames_sha256": hashlib.sha256(data.eval_frames_df.to_csv(index=False).encode("utf-8")).hexdigest(),
        "load_seconds": load_seconds,
        "train_embryos": train_embryos,
        "v0_embryos": v0_embryos,
        "seeds": {**data.seeds, "inner_split": M2_INNER_SPLIT_SEED},
    }
    if case.endswith("_fit"):
        _fit_case(case, path, data, provenance, probe)
    else:
        _eval_case(case, path, root, data, provenance, probe)


def _archive(root, target):
    target.mkdir()
    tar_path = target.with_suffix(".tar")
    subprocess.run(["git", "archive", "--format=tar", f"--output={tar_path}", BASELINE], cwd=root, check=True)
    with tarfile.open(tar_path) as contents:
        contents.extractall(target, filter="data")
    (target / "data").symlink_to(root / "data", target_is_directory=True)
    local_config = Path("configs/paths.local.yaml")
    if (root / local_config).is_file():
        shutil.copyfile(root / local_config, target / local_config)


def _compare_provenance(old, new):
    left = _read_json(old / "provenance.json")
    right = _read_json(new / "provenance.json")
    for field in (
        "train_embryos", "v0_embryos", "seeds", "r_s_sha256", "evaluation_frames_sha256",
        "versions", "torch_threads", "torch_interop_threads",
    ):
        _assert_json_equal(left[field], right[field], field)
    for field in ("generator_kwargs", "specs"):
        if field in left:
            _assert_json_equal(left[field], right[field], field)
    _assert_json_equal(
        [[p["name"], p["sha256"]] for p in left["inputs"]],
        [[p["name"], p["sha256"]] for p in right["inputs"]],
        "loader_input_hashes",
    )


def _compare_arrays(old, new, filename):
    import numpy as np

    with np.load(old / filename, allow_pickle=False) as left, np.load(new / filename, allow_pickle=False) as right:
        _assert_json_equal(left.files, right.files, f"{filename}.keys")
        for key in left.files:
            _assert_array_equal(left[key], right[key], f"{filename}.{key}")
        return len(left.files)


def _compare(case, old, new):
    if case != "c56_block1":
        _compare_provenance(old, new)
    if not case.endswith("_fit"):
        rows = [_read_json(path / "evaluation.json")["inner"]["rows"] for path in (old, new)]
        if case == "c50_inner":
            rows = [[row for row in side if row["generator"] in {"R", "L0"}] for side in rows]
        expected = 6 if case == "c50_inner" else 9
        if any(len(side) != expected for side in rows):
            raise Mismatch(f"inner.rows: expected {expected} rows, got {[len(side) for side in rows]}")
        _assert_json_equal(*rows, "inner.rows")
        return {"rows": expected, "rows_sha256": _json_sha256(rows[0])}

    import numpy as np
    import torch

    left, right = (
        torch.load(path / "state_dict.pt", map_location="cpu", weights_only=True) for path in (old, new)
    )
    _assert_json_equal(sorted(left), sorted(right), "state_dict keys")
    counts = {}
    for operator, state in left.items():
        _assert_json_equal(sorted(state), sorted(right[operator]), f"{operator} keys")
        for name, tensor in state.items():
            _assert_tensor_equal(tensor, right[operator][name], f"{operator}.{name}")
        counts[operator] = len(state)
    _compare_arrays(old, new, "training_arrays.npz")
    old_rng, new_rng = [_read_json(path / "rng_exit.json") for path in (old, new)]
    expected_streams = {
        "embryo4d.models.division.DivisionOperator.fit",
        "embryo4d.models.migration.MigrationOperator.fit",
    }
    if case == "c56_fit":
        expected_streams.add("embryo4d.models.repulsion.fit_repulsion")
    if not expected_streams <= {stream["caller"] for stream in old_rng}:
        raise Mismatch(f"training RNG instrumentation missed a baseline stream: {expected_streams}")
    _assert_json_equal(old_rng, new_rng, "training_rng_exit")
    old_repulsion = _read_json(old / "repulsion.json")
    _assert_json_equal(old_repulsion, _read_json(new / "repulsion.json"), "U14")
    with np.load(new / "training_arrays.npz", allow_pickle=False) as arrays:
        result = {key: arrays[key].tolist() for key in arrays.files}
    result.update({"tensors": counts, "numpy_rng_streams": len(old_rng)})
    if old_repulsion is not None:
        result["u14"] = {key: old_repulsion[key] for key in ("alpha", "alpha_ci", "n_pairs", "n_boot")}
    if case == "c50_fit":
        _assert_json_equal(_read_json(old / "trajectory.json"), _read_json(new / "trajectory.json"), "trajectory")
        result["trajectory_frames"] = _compare_arrays(old, new, "trajectory_positions.npz")
    return result


def _historical_inputs(root, path):
    from embryo4d.manifest import sha256_file

    blocks = root / HISTORY / "blocks_raw.json"
    manifest_path = root / HISTORY / "manifest.json"
    manifest = _read_json(manifest_path)
    recorded = _read_json(blocks)
    if manifest["git"]["commit"] != BASELINE or recorded["_meta"]["commit"] != BASELINE:
        raise Mismatch("c56 historical commit differs from the frozen baseline")
    expected = {
        blocks: manifest["outputs"]["blocks_raw.json"],
        root / C56_WEIGHTS / "repulsion_fit_C2.json": recorded["_meta"]["repulsion_fit_sha256"],
        root / C56_WEIGHTS / "mig_C2_c56.pt": recorded["_meta"]["weights_sha256"]["c56"]["migration"],
        root / C50_WEIGHTS / "div_C2_c50.pt": recorded["_meta"]["weights_sha256"]["c56"]["division"],
        root / C50_WEIGHTS / "mig_C2_c50.pt": recorded["_meta"]["weights_sha256"]["c50"]["migration"],
    }
    for artifact, digest in expected.items():
        if sha256_file(artifact) != digest:
            raise Mismatch(f"historical input hash differs from the recorded hash: {artifact}")
    _write_json(path / "evaluation.json", recorded["c56_block1"])
    return {
        str(p): sha256_file(p) for p in (
            *expected, manifest_path, root / C56_WEIGHTS / "mig_C2_c56.json",
            root / C50_WEIGHTS / "div_C2_c50.json", root / C50_WEIGHTS / "mig_C2_c50.json",
        )
    }


def _run_worker(case, path, tree, root, env):
    path.mkdir(parents=True)
    command = [sys.executable, "-B", "-u", str(SCRIPT), "--worker", case, str(path), str(root)]
    print(f"{case}: running {path.name}", flush=True)
    started = time.perf_counter()
    with (path / "worker.log").open("w", encoding="utf-8") as log:
        result = subprocess.run(command, cwd=tree, env=env, stdout=log, stderr=subprocess.STDOUT)
    _write_json(path / "invocation.json", {
        "command": command, "returncode": result.returncode, "seconds": time.perf_counter() - started,
    })
    if result.returncode:
        raise RuntimeError(f"{path.name} worker exited {result.returncode}; see {path / 'worker.log'}")


def _run(root, output):
    from embryo4d.manifest import get_git_info, hash_paths, sha256_file, write_manifest

    git_info = get_git_info(root)
    if git_info["commit"] is None or git_info["dirty"] is not False:
        raise RuntimeError("A2 requires a clean committed checkout to identify the new code")
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    status = {"started_at": datetime.now(UTC).isoformat(), "checks": {}, "status": "running"}
    inputs = {str(SCRIPT): sha256_file(SCRIPT)}
    env = os.environ.copy()
    if env.get("EMBRYO4D_CONFIG"):
        env["EMBRYO4D_CONFIG"] = str(Path(env["EMBRYO4D_CONFIG"]).resolve())
    thread_vars = {k: env.get(k) for k in (
        "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
        "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "PYTHONHASHSEED",
    )}
    params = {
        "command": [sys.executable, *sys.argv],
        "baseline": BASELINE,
        "fold": 0,
        "frame": "centered",
        "thread_environment": thread_vars,
        "rollout_seed": ROLLOUT_SEED,
        "repulsion_comparison": "Full U14 JSON with compare=False boot_seconds recorded in timing.json.",
    }
    case = "historical_inputs"
    try:
        historical_dir = output / "c56_block1/historical"
        historical_dir.mkdir(parents=True)
        inputs.update(_historical_inputs(root, historical_dir))
        with tempfile.TemporaryDirectory(prefix="m2-default-path-") as temp:
            baseline_tree = Path(temp).resolve() / "baseline"
            case = "baseline_archive"
            _archive(root, baseline_tree)
            for case in CHECKS:
                case_started = time.perf_counter()
                new = output / case / "new"
                old = output / case / ("historical" if case == "c56_block1" else "baseline")
                if case != "c56_block1":
                    _run_worker(case, old, baseline_tree, root, env)
                _run_worker(case, new, root, root, env)
                details = _compare(case, old, new)
                status["checks"][case] = {
                    "status": "equal", "seconds": time.perf_counter() - case_started, **details,
                }
                _write_json(output / "checks.json", status)
                print(f"{case}: equal", flush=True)
        status["status"] = "passed"
    except Exception as exc:
        status["status"] = "stopped"
        status["checks"][case] = {"status": "failed", "reason": str(exc), "seconds_since_start": time.perf_counter() - started}
        raise RuntimeError(f"A2 stopped at {case}: {exc}. Artifacts: {output}") from exc
    finally:
        status["elapsed_seconds"] = time.perf_counter() - started
        _write_json(output / "checks.json", status)
        for path in output.glob("*/*/provenance.json"):
            for entry in _read_json(path)["inputs"]:
                inputs[entry["path"]] = entry["sha256"]
        outputs = hash_paths((path for path in output.rglob("*") if path.is_file()), output)
        manifest = write_manifest(
            output, SCRIPT.stem, root, params, inputs, outputs, extra=status, git_info=git_info,
        )
        print(f"Manifest: {manifest} ({sha256_file(manifest)})", flush=True)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        _, _, case, path, root = sys.argv
        tree = Path.cwd()
        sys.path[:0] = [str(tree / "src"), str(tree / "scripts")]
        _worker(case, Path(path), Path(root))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for raw and compared A2 artifacts")
    args = parser.parse_args()
    root = SCRIPT.parents[1]
    sys.path.insert(0, str(root / "src"))
    try:
        _run(root, args.output_dir.resolve())
    except RuntimeError as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
