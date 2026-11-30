#!/usr/bin/env python3
"""Read-only test for the TienKung Orin1 ROS 2 -> ZMQ JPEG image server.

Examples:
  /usr/bin/python3.10 check_zmq_camera_orin1.py
  /usr/bin/python3.10 check_zmq_camera_orin1.py --host 10.1.95.18
  /usr/bin/python3.10 check_zmq_camera_orin1.py --save test_orin1_camera.jpg
"""

import argparse

import cv2
import numpy as np
import zmq


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", help="IP of the ZMQ image server")
    parser.add_argument("--port", type=int, default=5558, help="ZMQ server port")
    parser.add_argument("--timeout", type=float, default=10, help="Receive timeout in seconds")
    parser.add_argument("--save", metavar="PATH", help="Optionally save the received JPEG image")
    args = parser.parse_args()

    ctx = zmq.Context()
    sock = ctx.socket(zmq.SUB)
    sock.setsockopt(zmq.SUBSCRIBE, b"")
    sock.setsockopt(zmq.RCVTIMEO, int(args.timeout * 1000))
    sock.setsockopt(zmq.LINGER, 0)
    endpoint = f"tcp://{args.host}:{args.port}"
    sock.connect(endpoint)

    print(f"Checking Orin1 ZMQ camera at {endpoint}...", flush=True)

    try:
        data = sock.recv()
        img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)

        if img is None:
            print("ERROR: Cannot decode image")
            return 1

        print("CAMERA SUCCESS!")
        print("Resolution:", img.shape)
        if args.save:
            if cv2.imwrite(args.save, img):
                print("Saved image:", args.save)
            else:
                print("ERROR: Could not save image:", args.save)
                return 1
        return 0
    except zmq.Again:
        print("ERROR: No ZMQ frames received")
        return 1
    finally:
        sock.close()
        ctx.term()


if __name__ == "__main__":
    raise SystemExit(main())
