#!/usr/bin/env python3

import argparse
import h5py
import cv2
import numpy as np
import os

CAMERA_KEY = "camera_observations/color_images/camera_head"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("hdf5_file")
    parser.add_argument("--output", default="hdf5_camera.mp4")
    parser.add_argument("--fps", type=float, default=30.0)
    args = parser.parse_args()

    with h5py.File(args.hdf5_file, "r") as f:

        if CAMERA_KEY not in f:
            print(f"Camera dataset not found: {CAMERA_KEY}")
            return

        dataset = f[CAMERA_KEY]
        total_frames = len(dataset)

        print(f"HDF5: {args.hdf5_file}")
        print(f"Camera: {CAMERA_KEY}")
        print(f"Frames: {total_frames}")

        # Decode first frame to get dimensions
        first_encoded = np.asarray(dataset[0], dtype=np.uint8)
        first_frame = cv2.imdecode(first_encoded, cv2.IMREAD_COLOR)

        if first_frame is None:
            print("Could not decode first frame.")
            return

        height, width = first_frame.shape[:2]

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        writer = cv2.VideoWriter(
            args.output,
            fourcc,
            args.fps,
            (width, height)
        )

        for i in range(total_frames):

            encoded = np.asarray(dataset[i], dtype=np.uint8)
            frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)

            if frame is None:
                print(f"Skipping bad frame {i}")
                continue

            cv2.putText(
                frame,
                f"Frame {i + 1}/{total_frames}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            writer.write(frame)

            if i % 100 == 0:
                print(f"Processing {i}/{total_frames}")

        writer.release()

    print()
    print(f"Saved video: {os.path.abspath(args.output)}")


if __name__ == "__main__":
    main()
