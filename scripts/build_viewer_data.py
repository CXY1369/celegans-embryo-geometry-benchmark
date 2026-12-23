"""Build local viewer assets for the allowlisted Sample04 SegCell frames."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from embryo4d.audit.seg_facts import StatPairs
from embryo4d.config import find_repo_root, load_config
from embryo4d.io.cshaper import list_segcell_files, read_name_dictionary, read_segcell_labels, read_stat_csv
from embryo4d.manifest import sha256_file
from embryo4d.viz.glb import SCENE_AXES, to_scene, write_glb
from embryo4d.viz.meshes import _label_mesh, cell_step, frame_meshes
from embryo4d.viz.smooth import SURFACE_PARAMS, pair_overlap, smooth_label_mesh, surface_deviation

EMBRYO = 'Sample04'
PROBE_FRAMES = (1, 75, 150)
SIZE_LIMIT = 400_000_000


def cell_index(cells, known_names):
    result = {}
    for row in cells.itertuples(index=False):
        founder = row.founder if pd.notna(row.founder) and row.founder else 'early'
        result[row.cell] = dict(
            group=founder if row.cell in known_names else 'unnamed',
            mother=row.mother if pd.notna(row.mother) and row.mother else None,
            birth_frame=int(row.birth_frame), end_frame=int(row.end_frame),
        )
    return result


def _top_contacts(areas, meshes, geometry, voxel):
    name_counts = Counter(mesh['name'] for mesh in meshes)
    labels = {mesh['name']: mesh['label'] for mesh in meshes
              if mesh['name'] is not None and name_counts[mesh['name']] == 1}
    pairs = sorted(((-area, a, b) for (a, b), area in areas.items()
                    if a in labels and b in labels and area > 0))[:20]
    return [dict(names=[a, b], labels=[labels[a], labels[b]], area_um2=float(-negative_area),
                 overlap_um3=float(pair_overlap(geometry[labels[a]], geometry[labels[b]], voxel_um=voxel)))
            for negative_area, a, b in pairs]


def _surface_summary(metrics, fallback, fallback_raw, count):
    volumes = np.array([row['volume_ratio'] for row in metrics])
    return dict(
        n_cells=len(metrics), volume_ratio_median=float(np.median(volumes)),
        volume_ratio_min=float(volumes.min()), volume_ratio_max=float(volumes.max()),
        abs_volume_error_p95=float(np.percentile(np.abs(volumes - 1), 95)),
        dev_p95_um_median=float(np.median([row['dev_p95_um'] for row in metrics])),
        dev_max_um_max=max(row['dev_max_um'] for row in metrics),
        n_faces_median=float(np.median([row['n_faces'] for row in metrics])),
        fold_p95_deg_median=float(np.median([row['fold_p95_deg'] for row in metrics])),
        fallback=fallback, fallback_raw_labels=sorted(fallback_raw), bytes=count,
    )


def _build_frame(task):
    frame, raw, output, names, voxel, rotation, origin, surface, areas = task
    metrics = []
    geometry = {}
    fallback_raw = set()
    contact_names = set().union(*areas) if areas else set()

    def measured_mesh(label, mask, lo, step):
        try:
            if surface == 'raw':
                vertices, faces, stride = _label_mesh(label, mask, lo, step)
            else:
                vertices, faces, stride, fallback = smooth_label_mesh(surface, label, mask, lo, step)
                if fallback:
                    fallback_raw.add(label)
            metrics.append(surface_deviation(mask, lo, vertices, faces, voxel_um=voxel))
        except (ValueError, RuntimeError) as exc:
            raise ValueError(f'{surface} label {label}: {exc}') from exc
        if names.get(label) in contact_names:
            geometry[label] = (vertices, faces)
        return vertices, faces, stride

    try:
        labels = read_segcell_labels(raw)
        meshes = frame_meshes(labels, names, voxel, rotation, origin,
                              mesher=measured_mesh if areas is not None else None)
    except (ValueError, RuntimeError) as exc:
        raise ValueError(f'Frame {frame}: {exc}') from exc
    for mesh in meshes:
        if mesh['label'] in fallback_raw:
            mesh['fallback_raw'] = True
    file = f'frame_{frame:03}.glb'
    count = write_glb(output / file, meshes, extras={'embryo': EMBRYO, 'frame': frame})
    # A failed K3 step-1 mesh raises above, so each successful K3 frame has zero fallbacks.
    fallback = 0
    if surface in ('raw', 'K1'):
        fallback = sum(m['step'] < cell_step(m['n_voxels']) for m in meshes)
    elif surface == 'K2':
        fallback = len(fallback_raw)
    result = dict(
        frame=frame, n_cells=len(meshes), n_unnamed=sum(m['name'] is None for m in meshes), file=file,
        bytes=count, triangles=sum(len(m['faces']) for m in meshes),
        steps=dict(sorted(Counter(m['step'] for m in meshes).items())), fallback=fallback,
        names=[m['name'] or f"unnamed_{m['label']}" for m in meshes],
    )
    if areas is not None:
        result['surface_summary'] = _surface_summary(metrics, fallback, fallback_raw, count)
        result['overlap'] = _top_contacts(areas, meshes, geometry, voxel)
    return result


def _write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n')


def _build(frames, cfg, files, names, transform, output, *, workers, surface='raw', contacts=None):
    tasks = [(f, files[f], output, names, cfg.seg_voxel_um,
              np.array(transform['rotation_seg_to_body']), np.array(transform['origin_um']),
              surface, contacts[f] if contacts is not None else None) for f in frames]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_build_frame, tasks))


def _build_dataset(selected, cfg, files, names, transform, output, *, workers, surface='raw', measure_raw=False):
    """Write frame assets and the real viewer index to an existing staging directory."""
    start = datetime.now(timezone.utc).isoformat()
    traj, cells, events = (
        table.loc[table.embryo.eq(EMBRYO)].copy() for table in (
            pd.read_csv(cfg.derived_dir / f'{file}.csv') for file in ('trajectories', 'cells', 'events')
        )
    )
    times = traj.groupby('frame').t_min.first()
    nuclei = {}
    for frame, rows in traj[traj.frame.isin(selected)].groupby('frame'):
        points = to_scene(rows[['ap', 'lr', 'dv']].to_numpy())
        nuclei[str(frame)] = [[name, *point] for name, point in zip(rows.cell, points.tolist(), strict=True)]
    divisions = [
        dict(birth_frame=int(row.birth_frame), frame_t_min=float(times[row.birth_frame]),
             t_div_min=float(row.t_div_min), mother=row.mother, daughters=[row.daughter_1, row.daughter_2])
        for row in events[events.birth_frame.isin(selected)].itertuples(index=False)
    ]
    data = dict(embryo=EMBRYO, source='CShaper SegCell', voxel_um=cfg.seg_voxel_um,
                units='um', axes=SCENE_AXES, cells=cell_index(cells, set(names.values())),
                divisions=divisions, nuclei=nuclei)
    code = ['src/embryo4d/viz/meshes.py', 'src/embryo4d/viz/glb.py', 'scripts/build_viewer_data.py']
    contacts = None
    if surface != 'raw' or measure_raw:
        stat = StatPairs(read_stat_csv(cfg.dataset_g_dir / EMBRYO / f'{EMBRYO}_Stat.csv'))
        contacts = {f: stat.named_pairs(f, set(names.values())) for f in selected}
    if surface != 'raw':
        code.append('src/embryo4d/viz/smooth.py')
    manifest = dict(
        code_sha256={name: sha256_file(cfg.repo_root / name) for name in code}, input_frames=len(selected),
        commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=cfg.repo_root, text=True).strip(),
        started_at=start,
    )
    rows = _build(selected, cfg, files, names, transform, output,
                  workers=workers, surface=surface, contacts=contacts)
    for row in rows:
        for name in row['names']:
            if name not in data['cells']:
                data['cells'][name] = dict(group='unnamed' if name.startswith('unnamed_') else 'early',
                                           mother=None, birth_frame=None, end_frame=None)
    data['frames'] = [dict(**{k: row[k] for k in ('frame', 'n_cells', 'n_unnamed', 'file', 'bytes')},
                           t_min=float(times[row['frame']])) for row in rows]
    manifest.update(finished_at=datetime.now(timezone.utc).isoformat(),
                    step_fallbacks={row['frame']: row['fallback'] for row in rows})
    if surface != 'raw':
        data['surface'] = dict(method=surface, params=SURFACE_PARAMS[surface],
                               frames={row['frame']: row['surface_summary'] for row in rows})
        manifest['surface'] = dict(method=surface, params=SURFACE_PARAMS[surface], workers=workers,
                                   overlap={row['frame']: row['overlap'] for row in rows})
    _write_json(output / 'index.json', data)
    _write_json(output / 'manifest.json', manifest)
    return rows


def _candidate_output(data, suffix):
    baseline = data / EMBRYO
    output = data / f'{EMBRYO}_{suffix}'
    if output.is_symlink() or output.resolve().is_relative_to(baseline.resolve()):
        raise ValueError(f'Unsafe candidate output path: {output}')
    return output


def _selected_frames(spec, files, parser):
    if spec == 'all':
        return list(files)
    try:
        if '-' in spec:
            lo, hi = map(int, spec.split('-'))
            if lo not in files or hi not in files:
                parser.error('Frame range is empty or unavailable')
            chosen = list(range(lo, hi + 1))
        else:
            chosen = sorted(set(map(int, spec.split(','))))
    except ValueError:
        parser.error('--frames must be all, a-b, or a comma-separated list of frame numbers')
    if not chosen or not set(chosen) <= files.keys():
        parser.error('Frame range is empty or unavailable')
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--embryo', required=True, choices=[EMBRYO])
    parser.add_argument('--frames', required=True)
    parser.add_argument('--surface', choices=['raw', *SURFACE_PARAMS], default='raw')
    parser.add_argument('--publish', action='store_true', help='Build the selected K3 surface in Sample04_smooth')
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    surface = args.surface
    if args.publish and (surface != 'K3' or args.frames != 'all'):
        parser.error('--publish requires --surface K3 --frames all')
    suffix = 'smooth' if args.publish else surface
    if surface != 'raw':
        if args.probe:
            parser.error('--probe only supports raw')
        try:
            output = _candidate_output(find_repo_root() / 'viewer/data', suffix)
        except (ValueError, RuntimeError) as exc:
            parser.error(str(exc))
        if output.exists() and not args.force:
            parser.error(f'Output exists: {output}')
    cfg = load_config()
    files = list_segcell_files(cfg.dataset_g_dir, args.embryo)
    selected = _selected_frames(args.frames, files, parser)
    if args.publish and set(selected) != set(range(1, 151)):
        parser.error('--publish requires all Sample04 frames 1–150')
    names = read_name_dictionary(cfg.dataset_g_dir / 'name_dictionary.csv')
    transform = json.loads((cfg.derived_dir / 'transforms/Sample04.json').read_text())
    if args.probe:
        with TemporaryDirectory(prefix='embryo4d-viewer-probe-') as tmp:
            results = _build(PROBE_FRAMES, cfg, files, names, transform, Path(tmp), workers=3)
        bounds = np.interp(np.arange(1, 151), PROBE_FRAMES, [r['bytes'] for r in results])
        for row in results:
            print(json.dumps({k: v for k, v in row.items() if k != 'names'}), flush=True)
        estimate = int(round(bounds.sum()))
        print(f'Estimated 150-frame GLB bytes: {estimate:,}', flush=True)
        return int(estimate > SIZE_LIMIT)
    if surface == 'raw':
        output = cfg.repo_root / 'viewer/data/Sample04'
        if output.exists() and not args.force:
            parser.error(f'Output exists: {output}')

    workers = 6 if surface == 'raw' else min(6, len(selected))
    with TemporaryDirectory(dir=output.parent, prefix='.Sample04-build-') as tmp:
        stage = Path(tmp)
        rows = _build_dataset(selected, cfg, files, names, transform, stage, workers=workers, surface=surface)
        if surface != 'raw':
            try:
                _candidate_output(output.parent, suffix)
            except (ValueError, RuntimeError) as exc:
                parser.error(str(exc))
        if args.publish and not output.exists():
            stage.rename(output)
        else:
            output.mkdir(exist_ok=args.force)
            for path in stage.iterdir():
                path.replace(output / path.name)
    print(f'{len(rows)} frames, {sum(row["bytes"] for row in rows):,} GLB bytes, '
          f'{sum(row["fallback"] for row in rows)} step fallbacks', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
