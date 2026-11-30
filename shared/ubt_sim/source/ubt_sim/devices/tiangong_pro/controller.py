from typing import Any
import time
import struct
import torch
import json
import numpy as np
import cv2
import omni.usd
from pxr import Gf, UsdGeom, Usd, UsdPhysics
try:
    from isaacsim.core.prims import RigidPrim
except ImportError:
    try:
        from omni.isaac.core.prims import RigidPrim
    except ImportError:
        RigidPrim = None
       
from ..device_base import DeviceBase
from .action_process import to_controller_data, to_ros_data

try:
    import zmq
    HAS_ZMQ = True
except ImportError:
    HAS_ZMQ = False

class TiangongProController(DeviceBase):
    """Controller for Tiangong Pro that receives actions via ZMQ bridge.
    This allows ROS 2 Humble (Python 3.10) to communicate with this environment (Python 3.11).
    """
    def __init__(self, env, **kwargs):
        super().__init__()
        self.env = env
        self.device = env.device
        self._last_camera_send_time = -1.0
        
        self._last_depth_send_time = -1.0
        # Initialize default action buffer
        self._action = {}
        self.apple_initial_pos = None  # To store original position for relative offset
        self.apple_initial_quat = None
        self.apple_start_z = None
        self.apple_was_lifted = False 
        self.reset_requested = False
       
        # Cache Prims
        self.apple_asset = self.env.scene["apple"]
        # Use simple Prim for plate to avoid RigidBody hierarchy issues (CUDA crash)
        self.plate_prim = self._init_prim("/World/envs/env_0/Scene/plate", rigid=False)

        if HAS_ZMQ:
            self.context = zmq.Context()
            # Subscriber for control commands
            self.sub_socket = self.context.socket(zmq.SUB)
            self.sub_socket.connect("tcp://127.0.0.1:5555")
            self.sub_socket.setsockopt_string(zmq.SUBSCRIBE, "")
            
            # Publisher for status feedback
            self.pub_socket = self.context.socket(zmq.PUB)
            self.pub_socket.setsockopt(zmq.SNDHWM, 1)
            self.pub_socket.bind("tcp://*:5556")

            # Publisher for camera images (raw multipart, for C++ bridge -> ROS2)
            self.img_socket = self.context.socket(zmq.PUB)
            self.img_socket.setsockopt(zmq.SNDHWM, 1) # Only keep latest image
            self.img_socket.bind("tcp://*:5557")

            # Publisher for JPEG images (single-part, for image_client.py)
            self.jpeg_socket = self.context.socket(zmq.PUB)
            self.jpeg_socket.setsockopt(zmq.SNDHWM, 1)
            self.jpeg_socket.bind("tcp://*:5558")

            # Unit_Test mode for JPEG port: prepend struct header for latency/frame-loss evaluation
            self.jpeg_unit_test = kwargs.get('jpeg_unit_test', True)
            self._jpeg_frame_count = 0

            print("[INFO] ZMQ Subscriber connected to tcp://127.0.0.1:5555")
            print("[INFO] ZMQ Publisher bound to tcp://*:5556")
            print("[INFO] ZMQ Image Publisher bound to tcp://*:5557")
            print("[INFO] ZMQ JPEG Image Publisher bound to tcp://*:5558")
        else:
            print("[WARNING] zmq not found. ZMQ control will not be available.")

    def __str__(self) -> str:
        return "Tiangong Pro ZMQ Controller"

    def _init_prim(self, prim_path, rigid=True):
        if not RigidPrim and rigid:
            print("[WARNING] RigidPrim class not available (isaacsim/omni.isaac.core not found)")
            rigid = False

        try:
            stage = omni.usd.get_context().get_stage()
            if stage:
                prim = stage.GetPrimAtPath(prim_path)
 	
                if prim.IsValid():
                    if not rigid:
                        print(f"[INFO] Prim (read-only) initialized: {prim_path}")
                        return prim

                    try:
                        try:
                            rp = RigidPrim(prim_path)
                        except TypeError:
                            rp = RigidPrim(prim_path=prim_path)

                        rp.initialize()

                        print(f"[INFO] RigidPrim initialized: {prim_path}")
                        return rp

                    except Exception as e:
                        print(
                            f"[WARNING] Failed to initialize RigidPrim for "
                            f"{prim_path}: {e}. Returning raw Prim."
                        )
                        return prim

                else:
                    print(f"[WARNING] Prim not found at {prim_path}")

        except Exception as e:
            print(f"[WARNING] Could not initialize RigidPrim {prim_path}: {e}")

        return None


    def reset(self):
        self._action = {}

        self.apple_start_z = None
        self.apple_was_lifted = False


        # Restore apple to its original starting position
        if hasattr(self, "apple_asset"):
            
            # Capture HOME only once, immediately after env.reset()
            if self.apple_initial_pos is None or self.apple_initial_quat is None:
                self.apple_initial_pos = (
                    self.apple_asset.data.root_pos_w[0]
                    .detach()
                    .cpu()
                    .numpy()
                    .copy()
                )

                self.apple_initial_quat = (
                    self.apple_asset.data.root_quat_w[0]
                    .detach()
                    .cpu()
                    .numpy()
                    .copy()
                )

                print(
                    f"[INIT] Apple HOME captured: "
                    f"{self.apple_initial_pos}"
                )

            else:
                pos = torch.tensor(
                    self.apple_initial_pos,
                    dtype=torch.float32,
                    device=self.device
                ).unsqueeze(0)

                quat = torch.tensor(
                    self.apple_initial_quat,
                    dtype=torch.float32,
                    device=self.device
                ).unsqueeze(0)

                root_pose = torch.cat((pos, quat), dim=-1)

                self.apple_asset.write_root_pose_to_sim(root_pose)

                zero_velocity = torch.zeros(
                    (1, 6),
                    dtype=torch.float32,
                    device=self.device
                )

                self.apple_asset.write_root_velocity_to_sim(
                    zero_velocity
                )

                print(
                    f"[RESET] Apple restored to HOME: "
                    f"{self.apple_initial_pos}"
                )
        self.reset_requested = False



    def reset_to_pose(self, pose_dict: dict[str, float]):
        """Reset the internal action buffer to a specific pose."""
        self._action = pose_dict.copy()

    def add_callback(self, key, func):
        pass

    def _get_status_from_sim(self) -> dict:
        """Fetch current robot state from simulation."""
        
        return to_ros_data(self.env)

    def _send_camera_data(self):
        """Fetch and send camera data over ZMQ."""
        if "camera" not in self.env.scene.keys():
            return
        

        camera = self.env.scene["camera"]
        camera_depth = self.env.scene["camera_depth"]
        try:
            rgb_tensor = camera.data.output["rgb"]
            depth_tensor = camera_depth.data.output.get("depth") if camera_depth.data.output is not None else None
            if rgb_tensor is None or rgb_tensor.shape[0] == 0:
                return

            # Pull tensors to CPU and convert to bytes
            rgb = rgb_tensor[0].cpu().numpy()

            depth_bytes = b""
            if depth_tensor is not None and depth_tensor.shape[0] != 0:
                # Convert to mm (x1000) and uint16 for standard ROS depth
                depth_img_meters = depth_tensor[0].cpu().numpy()
                depth_img_mm = depth_img_meters * 1000.0
                # Clip to safe range for uint16
                depth_img_mm = np.clip(depth_img_mm, 0, 65535)
                depth_img = depth_img_mm.astype(np.uint16)
                depth_bytes = depth_img.tobytes()

            # send raw bytes (preserve full quality)
            encoded_rgb = rgb.tobytes()

            metadata = {
                "width": rgb.shape[1],
                "height": rgb.shape[0],
                "format": "raw", # Raw bytes format
            }

            # Send as multi-part message (raw bytes for maximum quality)
            self.img_socket.send_json(metadata, flags=zmq.SNDMORE | zmq.NOBLOCK)
            self.img_socket.send(encoded_rgb, flags=zmq.SNDMORE | zmq.NOBLOCK)
            self.img_socket.send(depth_bytes, flags=zmq.NOBLOCK)

            return
        except Exception:
            return

    def _send_jpeg_camera_data(self):
        """Send JPEG-encoded camera data on port 5558 (image_client.py compatible)."""
        if "camera" not in self.env.scene.keys():
            return

        camera = self.env.scene["camera"]
        try:
            rgb_tensor = camera.data.output["rgb"]
            if rgb_tensor is None or rgb_tensor.shape[0] == 0:
                return

            rgb = rgb_tensor[0].cpu().numpy()  # (H, W, 3), RGB order
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

            # JPEG encode
            ret, buf = cv2.imencode('.jpg', bgr)
            if not ret:
                return

            msg = buf.tobytes()
            if self.jpeg_unit_test:
                msg = struct.pack('dI', time.time(), self._jpeg_frame_count) + msg
                self._jpeg_frame_count += 1

            self.jpeg_socket.send(msg, flags=zmq.NOBLOCK)
        except Exception:
            return

    def _get_prim_pose(self, prim_obj):
        """Helper to get position and rotation from a RigidPrim (or similar wrapper)."""

        current_pos = None
        current_rot = None

        # Case 1: get_world_pose
        if hasattr(prim_obj, "get_world_pose"):
            current_pos, current_rot = prim_obj.get_world_pose()

        # Case 2: get_world_poses
        elif hasattr(prim_obj, "get_world_poses"):
            positions, orientations = prim_obj.get_world_poses()

            if len(positions) > 0:
                current_pos = positions[0]
                current_rot = orientations[0]

                if isinstance(current_pos, torch.Tensor):
                    current_pos = current_pos.cpu().numpy()
 
                if isinstance(current_rot, torch.Tensor):
                    current_rot = current_rot.cpu().numpy()

        else:
            # Fallback: USD
            prim = getattr(prim_obj, "prim", None)

            if prim is None:
                prims = getattr(prim_obj, "prims", [])
                if len(prims) > 0:
                    prim = prims[0]

            # prim_obj itself may be a Usd.Prim
            if prim is None and isinstance(prim_obj, Usd.Prim):
                prim = prim_obj
 
            if prim:
                xform = UsdGeom.Xformable(prim)

                world_transform = xform.ComputeLocalToWorldTransform(
                    Usd.TimeCode.Default()
                )

                translation = world_transform.ExtractTranslation()
                rotation = world_transform.ExtractRotation().GetQuat()

                current_pos = [
                    translation[0],
                    translation[1],
                    translation[2]
                ]

                current_rot = np.array([
                    rotation.GetReal(),
                    rotation.GetImaginary()[0],
                    rotation.GetImaginary()[1],
                    rotation.GetImaginary()[2],
                ])

        return current_pos, current_rot

    def _set_prim_pose(self, prim_obj, pos, rot=None):
        """Helper to set position and rotation for a RigidPrim."""
        # Set pose
        if hasattr(prim_obj, "set_world_pose"):
            prim_obj.set_world_pose(position=pos, orientation=rot)
            if hasattr(prim_obj, "set_velocities"):
                zero_vel = np.zeros(6)
                prim_obj.set_velocities(zero_vel)
        elif hasattr(prim_obj, "set_world_poses"):
            device = prim_obj._device if hasattr(prim_obj, "_device") else "cuda:0"
            pos_tensor = torch.tensor([pos], dtype=torch.float32, device=device)
            rot_tensor = torch.tensor([rot], dtype=torch.float32, device=device) if rot is not None else None
            prim_obj.set_world_poses(positions=pos_tensor, orientations=rot_tensor, usd=False)
            if hasattr(prim_obj, "set_velocities"):
                vel_tensor = torch.zeros((1, 6), dtype=torch.float32, device=device)
                prim_obj.set_velocities(vel_tensor)

    def _set_prim_pose(self, prim_obj, pos, rot=None):
        """Helper to set position and rotation for a RigidPrim."""

        # Standard RigidPrim
        if hasattr(prim_obj, "set_world_pose"):
            prim_obj.set_world_pose(
                position=pos,
                orientation=rot
            )

            if hasattr(prim_obj, "set_velocities"):
                zero_vel = np.zeros(6)
                prim_obj.set_velocities(zero_vel)

        # Vectorized API
        elif hasattr(prim_obj, "set_world_poses"):
            device = (
                prim_obj._device
                if hasattr(prim_obj, "_device")
                else "cuda:0"
            )

            pos_tensor = torch.tensor(
                [pos],
                dtype=torch.float32,
                device=device
            )

            rot_tensor = (
                torch.tensor(
                    [rot],
                    dtype=torch.float32,
                    device=device
                )
                if rot is not None
                else None
            )

            prim_obj.set_world_poses(
                positions=pos_tensor,
                orientations=rot_tensor
            )

            if hasattr(prim_obj, "set_velocities"):
                vel_tensor = torch.zeros(
                    (1, 6),
                    dtype=torch.float32,
                    device=device
                )

                prim_obj.set_velocities(vel_tensor)

    def _apply_apple_offset(self):
        if "apple_offset" not in self._action:
            return

        try:
            offset = self._action.pop("apple_offset")

            if (
                self.apple_initial_pos is None
                or self.apple_initial_quat is None
            ):
                print(
                    "[WARNING] Apple HOME has not been captured yet"
                )
                return

            # Always calculate from the ORIGINAL HOME
            new_pos = torch.tensor(
                self.apple_initial_pos,
                dtype=torch.float32,
                device=self.device,
            )

            new_pos[0] += float(offset[0])
            new_pos[1] += float(offset[1])

            quat = torch.tensor(
                self.apple_initial_quat,
                dtype=torch.float32,
                device=self.device,
            )

            root_pose = torch.cat(
                (
                    new_pos.unsqueeze(0),
                    quat.unsqueeze(0),
                ),
                dim=-1,
            )

            self.apple_asset.write_root_pose_to_sim(root_pose)

            zero_velocity = torch.zeros(
                (1, 6),
                dtype=torch.float32,
                device=self.device,
            )

            self.apple_asset.write_root_velocity_to_sim(
                zero_velocity
            )

            print(
                f"[INFO] Applied apple offset: {offset}, "
                f"position={new_pos.detach().cpu().numpy()}"
            )

        except Exception as e:
            print(f"[WARNING] Apple offset error: {e}")

    def _get_apple_plate_dist(self):
        try:
            # Live apple position from Isaac Lab / PhysX
            apple_pos = (
                self.apple_asset.data.root_pos_w[0]
                .detach()
                .cpu()
                .numpy()
            )

            # -------------------------------------------------
            # NEW: check whether the apple was actually lifted
            # -------------------------------------------------
            apple_z = float(apple_pos[2])

            # Capture the normal table-height Z at beginning
            if self.apple_start_z is None:
                self.apple_start_z = apple_z

            # Apple must rise at least 3 cm
            if apple_z > self.apple_start_z + 0.03:
                self.apple_was_lifted = True


            # Get the actual USD prim for the plate
            plate_prim = getattr(self.plate_prim, "prim", self.plate_prim)

            if plate_prim is None or not plate_prim.IsValid():
                print("[TASK ERROR] Invalid plate prim")

                # IMPORTANT:
                # Don't return -1.0 because -1 < 0.01 means false success
                return 999.0


            # Compute actual visible plate geometry bounds
            bbox_cache = UsdGeom.BBoxCache(
                Usd.TimeCode.Default(),
                [
                    UsdGeom.Tokens.default_,
                    UsdGeom.Tokens.render,
                ],
            )

            world_bound = bbox_cache.ComputeWorldBound(plate_prim)
            aligned_box = world_bound.ComputeAlignedBox()

            bbox_min = np.array(aligned_box.GetMin(), dtype=float)
            bbox_max = np.array(aligned_box.GetMax(), dtype=float)

            # Actual geometric center of plate
            center_x = (bbox_min[0] + bbox_max[0]) * 0.5
            center_y = (bbox_min[1] + bbox_max[1]) * 0.5

            # Plate radii from actual geometry
            radius_x = (bbox_max[0] - bbox_min[0]) * 0.5
            radius_y = (bbox_max[1] - bbox_min[1]) * 0.5

            # Shrink usable area so apple must be safely INSIDE
            margin = 0.025  # 2.5 cm

            safe_rx = max(radius_x - margin, 0.001)
            safe_ry = max(radius_y - margin, 0.001)

            dx = (apple_pos[0] - center_x) / safe_rx
            dy = (apple_pos[1] - center_y) / safe_ry

            # Ellipse test
            # <= 1.0 means apple center is safely inside plate
            normalized = float(np.sqrt(dx * dx + dy * dy))

            if normalized <= 1.0:
                task_dist = 0.0
            else:
                # Positive distance outside safe plate region
                task_dist = (
                    normalized - 1.0
                ) * min(safe_rx, safe_ry)


            # -------------------------------------------------
            # NEW: reject "push apple onto plate" trajectories
            # -------------------------------------------------
            if not self.apple_was_lifted:
                final_task_dist = 999.0
            else:
                final_task_dist = task_dist


            # Debug once per second
            now = time.time()

            if not hasattr(self, "_last_dist_debug_time"):
                self._last_dist_debug_time = 0.0

            if now - self._last_dist_debug_time > 1.0:
                print(
                    f"[TASK] "
                    f"apple_xy=({apple_pos[0]:.4f}, {apple_pos[1]:.4f}) "
                    f"apple_z={apple_z:.4f} "
                    f"start_z={self.apple_start_z:.4f} "
                    f"lifted={self.apple_was_lifted} "
                    f"plate_center=({center_x:.4f}, {center_y:.4f}) "
                    f"inside={normalized <= 1.0} "
                    f"raw_task_dist={task_dist:.4f} "
                    f"final_task_dist={final_task_dist:.4f}"
                )

                self._last_dist_debug_time = now

            return float(final_task_dist)

        except Exception as e:
            print(f"[TASK ERROR] {e}")

            # Never use -1.0 here
            return 999.0

    def advance(self) -> dict[str, Any]:
        """
        Receive actions from ZMQ and send status back.
        """
        if HAS_ZMQ:
            # 1. Receive control commands
            while True:
                try:
                    msg = self.sub_socket.recv_json(flags=zmq.NOBLOCK)
                    self._action.update(msg)
                except zmq.Again:
                    break
            
            # 1.0 Handle Reset
            if "reset" in self._action:
                if self._action.pop("reset"):
                    self.reset_requested = True

            # 1.1 Apply Apple Offset
            self._apply_apple_offset()
            
            # 1.2 Check Task Dist
            dist = self._get_apple_plate_dist()
            if dist is None:
                print("[ERROR] task_dist unexpectedly None")
                dist = 1.0
            try:
                status = self._get_status_from_sim()
                status["task_dist"] = float(dist)
                self.pub_socket.send_json(status, flags=zmq.NOBLOCK)
            except Exception as e:
                print(f"[STATUS SEND ERROR] {type(e).__name__}: {e}")
            try:
                # send camera data (ignore timing return)
                self._send_camera_data()
            except Exception:
                pass
            try:
                self._send_jpeg_camera_data()
            except Exception:
                pass

        return {"tiangong_pro": to_controller_data(self._action,self.env)}

    def display_controls(self):
        """Display the controls."""
        if HAS_ZMQ:
            print("Tiangong Pro Controller: Full ROS Interface enabled via ZMQ Bridge")
            print("  - Command Sub: tcp://127.0.0.1:5555")
            print("  - Status Pub:  tcp://127.0.0.1:5556")
            print("  - Image Pub:   tcp://*:5557 (raw multipart)")
            print("  - JPEG Pub:    tcp://*:5558 (image_client compatible)")
