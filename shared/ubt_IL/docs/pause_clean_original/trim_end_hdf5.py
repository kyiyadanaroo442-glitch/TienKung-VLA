from pathlib import Path
import os
import sys

import h5py
import numpy as np

SRC = Path("/ubt_IL/dataset/sim_pick_place_hdf5_visual")
DST = Path("/ubt_IL/dataset/sim_pick_place_hdf5_visual_endtrim")

FPS = 30
THRESHOLD = 0.001

MAX_TRIM = 15       # At most 0.5 seconds
KEEP_STATIC = 12    # Retain 0.4 seconds

APPLY = "--apply" in sys.argv

files = sorted(SRC.glob("*/trajectory.hdf5"))

if not files:
    raise SystemExit("No source HDF5 episodes found.")

print(f"Mode: {'CREATE DATASET' if APPLY else 'DRY RUN'}")
print(f"Source episodes: {len(files)}")

total_removed = 0
changed = 0

for index, path in enumerate(files):
    with h5py.File(path, "r") as f:
        arm = f["action/arm_right_position_align/data"][:]
        hand = f["action/end_effector_right_position_align/data"][:]

        actions = np.concatenate([arm, hand], axis=1)
        n = len(actions)

        delta = np.max(
            np.abs(np.diff(actions, axis=0)),
            axis=1
        )

        stationary_pairs = 0

        for value in delta[::-1]:
            if value < THRESHOLD:
                stationary_pairs += 1
            else:
                break

        trim = min(
            MAX_TRIM,
            max(0, stationary_pairs - KEEP_STATIC)
        )

        keep = n - trim
        total_removed += trim

        if trim:
            changed += 1

        if index < 10:
            print(
                f"Episode {index}: "
                f"{n} -> {keep} frames | "
                f"removed {trim}"
            )

        if not APPLY:
            continue

        output = DST / path.parent.name / "trajectory.hdf5"
        output.parent.mkdir(parents=True, exist_ok=True)

        if output.exists():
            raise FileExistsError(
                f"Output already exists: {output}"
            )

        temporary = output.with_suffix(".partial.hdf5")

        try:
            with h5py.File(temporary, "w") as out:
                # Preserve file attributes
                for key, value in f.attrs.items():
                    out.attrs[key] = value

                def copy_item(name, obj):
                    if isinstance(obj, h5py.Group):
                        new_group = out.require_group(name)

                        for key, value in obj.attrs.items():
                            new_group.attrs[key] = value

                    elif isinstance(obj, h5py.Dataset):
                        # Trim all time-aligned fields identically
                        if obj.ndim >= 1 and obj.shape[0] == n:
                            data = obj[:keep]
                        else:
                            data = obj[()]

                        new_ds = out.create_dataset(
                            name,
                            data=data,
                            dtype=obj.dtype
                        )

                        for key, value in obj.attrs.items():
                            new_ds.attrs[key] = value

                f.visititems(copy_item)

            # Verify alignment before accepting the output
            with h5py.File(temporary, "r") as check:
                for key in [
                    "action/arm_right_position_align/data",
                    "action/end_effector_right_position_align/data",
                    "puppet/arm_right_position_align/data",
                    "camera_observations/color_images/camera_head",
                    "camera_observations/depth_images/camera_head",
                    "observations/timestamp",
                ]:
                    assert len(check[key]) == keep, key

            os.replace(temporary, output)

        except Exception:
            if temporary.exists():
                temporary.unlink()
            raise

print("\n========= SUMMARY =========")
print("Total episodes:", len(files))
print("Episodes shortened:", changed)
print("Total frames removed:", total_removed)
print("Equivalent time removed:", round(total_removed / FPS, 2), "s")

if APPLY:
    print("Cleaned dataset:", DST)
else:
    print("No files were modified.")
    print("Run again with --apply to create the cleaned dataset.")
