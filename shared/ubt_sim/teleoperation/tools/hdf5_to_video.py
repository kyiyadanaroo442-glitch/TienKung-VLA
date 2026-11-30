#!/usr/bin/env python3

import argparse
import h5py
import cv2
import numpy as np
import os

CAMERA_KEY = "camera_observations/color_images/camera_head"

parser = argparse.ArgumentParser()
parser.add_argument("hdf5_file")
parser.add_argument("--fps", type=float, default=30.0)
args = parser.parse_args()

src = args.hdf5_file

folder = os.path.basename(os.path.dirname(src))
output = f"episode_{folder}.avi"

with h5py.File(src, "r") as f:
    ds = f[CAMERA_KEY]

    first = cv2.imdecode(
        np.asarray(ds[0], dtype=np.uint8),
        cv2.IMREAD_COLOR
    )

    h, w = first.shape[:2]

    writer = cv2.VideoWriter(
        output,
        cv2.VideoWriter_fourcc(*"MJPG"),
        args.fps,
        (w, h)
    )

    if not writer.isOpened():
        raise RuntimeError("Could not open VideoWriter")

    for i in range(len(ds)):
        frame = cv2.imdecode(
            np.asarray(ds[i], dtype=np.uint8),
            cv2.IMREAD_COLOR
        )

        if frame is not None:
            writer.write(frame)

    writer.release()

print(f"Frames: {len(ds)}")
print(f"Saved: {os.path.abspath(output)}")
