#!/usr/bin/env python3
"""Conservatively shorten verified placement-hold candidates in a COPY of a TienKung HDF5 dataset."""
from pathlib import Path
import sys
import os
import h5py
import numpy as np

SRC = Path('/ubt_IL/dataset/sim_pick_place_hdf5_visual_endtrim')
DST = Path('/ubt_IL/dataset/sim_pick_place_hdf5_visual_pauseclean')
FPS = 30.0
EPS = 0.001
KEEP_EACH_SIDE = 12  # 0.4 seconds before and after the removed middle
APPLY = '--apply' in sys.argv

files = sorted(SRC.glob('*/trajectory.hdf5'))
if len(files) != 118:
    raise SystemExit(f'Expected 118 input episodes, found {len(files)}. Check SRC.')

print('Mode:', 'WRITE COPY' if APPLY else 'DRY RUN')
removed_total = 0
changed = 0
skipped = []
for episode_no, path in enumerate(files):
    with h5py.File(path, 'r') as f:
        arm = f['action/arm_right_position_align/data'][:]
        hand = f['action/end_effector_right_position_align/data'][:]
        actions = np.concatenate((arm, hand), axis=1)
        n = len(actions)
        stationary = np.max(np.abs(np.diff(actions, axis=0)), axis=1) < EPS

        runs = []
        start = None
        for i in range(len(stationary) + 1):
            still = i < len(stationary) and stationary[i]
            if still and start is None:
                start = i
            elif not still and start is not None:
                pairs = i - start
                if (1.35 <= pairs / FPS <= 1.85 and
                        0.65 <= start / n <= 0.85 and
                        i < 0.90 * n):
                    runs.append((start, i))
                start = None

        # Refuse ambiguous placement holds: leave episode unaltered.
        if len(runs) == 1:
            s, e = runs[0]
            remove_first = s + KEEP_EACH_SIDE
            remove_last = e - KEEP_EACH_SIDE
            remove_count = max(0, remove_last - remove_first + 1)
            if remove_count:
                # The retained action vectors bordering the splice must match.
                border_diff = np.max(np.abs(actions[remove_first - 1] - actions[remove_last + 1]))
                if border_diff > EPS:
                    raise ValueError(f'Discontinuous action splice: {path}: {border_diff}')
        else:
            remove_count = 0
            skipped.append(path.parent.name)

        if remove_count:
            indices = np.r_[np.arange(remove_first), np.arange(remove_last + 1, n)]
        else:
            indices = np.arange(n)
        changed += bool(remove_count)
        removed_total += remove_count
        if episode_no < 10 or not remove_count:
            print(f'{path.parent.name}: {n} -> {len(indices)} frames; '
                  f'removed={remove_count}; candidates={len(runs)}')

        if not APPLY:
            continue
        out_path = DST / path.parent.name / 'trajectory.hdf5'
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.exists():
            raise FileExistsError(f'Existing output, refusing overwrite: {out_path}')
        temp_path = out_path.with_suffix('.partial.hdf5')
        try:
            with h5py.File(temp_path, 'w') as out:
                for k, v in f.attrs.items():
                    out.attrs[k] = v

                def copy(name, obj):
                    if isinstance(obj, h5py.Group):
                        dest = out.require_group(name)
                    else:
                        if obj.ndim and obj.shape[0] == n:
                            arr = obj[indices]
                            if name == 'observations/timestamp' and remove_count:
                                # Preserve existing jitter, but close the time gap at the splice.
                                original_ts = obj[:]
                                step = float(np.median(np.diff(original_ts)))
                                if not np.isfinite(step) or step <= 0:
                                    raise ValueError(f'Invalid timestamps in {path}')
                                gap = float(original_ts[remove_last + 1] - original_ts[remove_first - 1] - step)
                                arr = arr.copy()
                                arr[remove_first:] -= gap
                                if not np.all(np.diff(arr) > 0):
                                    raise ValueError(f'Nonmonotonic corrected timestamps in {path}')
                        else:
                            arr = obj[()]
                        dest = out.create_dataset(name, data=arr, dtype=obj.dtype)
                    for k, v in obj.attrs.items():
                        dest.attrs[k] = v

                f.visititems(copy)

            with h5py.File(temp_path, 'r') as check:
                keys = (
                    'action/arm_right_position_align/data',
                    'action/end_effector_right_position_align/data',
                    'puppet/arm_right_position_align/data',
                    'puppet/end_effector_right_position_align/data',
                    'camera_observations/color_images/camera_head',
                    'camera_observations/depth_images/camera_head',
                    'observations/timestamp',
                )
                for k in keys:
                    assert len(check[k]) == len(indices), (path, k)
            os.replace(temp_path, out_path)
        except Exception:
            temp_path.unlink(missing_ok=True)
            raise

print(f'\nEpisodes: {len(files)}, shortened: {changed}, skipped: {len(skipped)}')
print(f'Removed frames: {removed_total}; equivalent: {removed_total / FPS:.1f} seconds total')
if skipped:
    print('Skipped episode folders (manual review):', ', '.join(skipped))
print('Output:', DST if APPLY else '(dry run; nothing written)')
