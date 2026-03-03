#!/usr/bin/env python3
"""RViz mesh visualizer for PX4 VTOL instances."""

import math
import os
from dataclasses import dataclass
from typing import Optional
from xml.etree import ElementTree as ET

import numpy as np
import rclpy
from geometry_msgs.msg import Point, Quaternion
from px4_msgs.msg import VehicleAttitude, VehicleLocalPosition, VehicleOdometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Float32MultiArray
from visualization_msgs.msg import Marker, MarkerArray


@dataclass
class MeshConfig:
    resource: str
    scale: np.ndarray
    rpy_offset: np.ndarray
    xyz_offset: np.ndarray


@dataclass
class InstanceState:
    map_xy: Optional[np.ndarray] = None
    z_up: Optional[float] = None
    quat_odom_ned_frd: Optional[np.ndarray] = None
    quat_att_ned_frd: Optional[np.ndarray] = None
    heading_ned: Optional[float] = None


def _parse_instances(raw: str, default_n: int) -> list[int]:
    raw_instances = raw.strip()
    if raw_instances:
        return sorted(int(x.strip()) for x in raw_instances.split(",") if x.strip())
    return list(range(default_n))


def _topic_with_prefix(prefix: str, topic: str) -> str:
    t = topic.strip()
    if not t:
        raise ValueError("Topic cannot be empty")
    if not t.startswith("/"):
        t = "/" + t
    p = prefix.strip()
    if not p:
        return t
    if not p.startswith("/"):
        p = "/" + p
    return f"{p}{t}"


def _parse_pose_text(text: str) -> np.ndarray:
    parts = [p for p in text.strip().split() if p]
    values = [float(v) for v in parts]
    if len(values) == 3:
        values = values + [0.0, 0.0, 0.0]
    if len(values) != 6:
        raise ValueError(f"Expected pose with 6 values, got {values}")
    return np.array(values, dtype=float)


def _rpy_to_matrix(rpy: np.ndarray) -> np.ndarray:
    roll, pitch, yaw = rpy.tolist()
    cr = math.cos(roll)
    sr = math.sin(roll)
    cp = math.cos(pitch)
    sp = math.sin(pitch)
    cy = math.cos(yaw)
    sy = math.sin(yaw)

    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=float,
    )


def _matrix_to_quat(R: np.ndarray) -> np.ndarray:
    trace = float(np.trace(R))
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * s
        qx = (R[2, 1] - R[1, 2]) / s
        qy = (R[0, 2] - R[2, 0]) / s
        qz = (R[1, 0] - R[0, 1]) / s
    else:
        if R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
            qw = (R[2, 1] - R[1, 2]) / s
            qx = 0.25 * s
            qy = (R[0, 1] + R[1, 0]) / s
            qz = (R[0, 2] + R[2, 0]) / s
        elif R[1, 1] > R[2, 2]:
            s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
            qw = (R[0, 2] - R[2, 0]) / s
            qx = (R[0, 1] + R[1, 0]) / s
            qy = 0.25 * s
            qz = (R[1, 2] + R[2, 1]) / s
        else:
            s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
            qw = (R[1, 0] - R[0, 1]) / s
            qx = (R[0, 2] + R[2, 0]) / s
            qy = (R[1, 2] + R[2, 1]) / s
            qz = 0.25 * s
    quat = np.array([qw, qx, qy, qz], dtype=float)
    norm = np.linalg.norm(quat)
    if norm > 0.0:
        quat /= norm
    return quat


def _quat_to_matrix(quat: np.ndarray) -> np.ndarray:
    qw, qx, qy, qz = quat.tolist()
    n = qw * qw + qx * qx + qy * qy + qz * qz
    if n == 0.0:
        return np.eye(3, dtype=float)
    s = 2.0 / n
    wx = s * qw * qx
    wy = s * qw * qy
    wz = s * qw * qz
    xx = s * qx * qx
    xy = s * qx * qy
    xz = s * qx * qz
    yy = s * qy * qy
    yz = s * qy * qz
    zz = s * qz * qz
    return np.array(
        [
            [1.0 - (yy + zz), xy - wz, xz + wy],
            [xy + wz, 1.0 - (xx + zz), yz - wx],
            [xz - wy, yz + wx, 1.0 - (xx + yy)],
        ],
        dtype=float,
    )


def _convert_quat_ned_frd_to_enu_flu(quat_ned_frd: np.ndarray) -> np.ndarray:
    R_ned_frd = _quat_to_matrix(quat_ned_frd)
    C_enu_ned = np.array(
        [
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=float,
    )
    D_frd_flu = np.diag([1.0, -1.0, -1.0])
    R_enu_flu = C_enu_ned @ R_ned_frd @ D_frd_flu
    return _matrix_to_quat(R_enu_flu)


def _resolve_mesh_resource(model_dir: str, uri: str) -> str:
    if uri.startswith("file://"):
        return uri[7:]
    if uri.startswith("model://"):
        rel = uri[len("model://") :]
        parts = rel.split("/", 1)
        rel_path = parts[1] if len(parts) > 1 else ""
        return os.path.join(model_dir, rel_path)
    return os.path.join(model_dir, uri)


def _read_mesh_from_sdf(model_dir: str, model_sdf: str) -> MeshConfig:
    sdf_path = os.path.join(model_dir, model_sdf)
    if not os.path.exists(sdf_path):
        raise FileNotFoundError(f"SDF not found: {sdf_path}")

    tree = ET.parse(sdf_path)
    root = tree.getroot()

    mesh_uri = None
    mesh_scale = np.array([1.0, 1.0, 1.0], dtype=float)
    visual_pose = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)

    for visual in root.iter("visual"):
        pose_el = visual.find("pose")
        if pose_el is not None and pose_el.text:
            visual_pose = _parse_pose_text(pose_el.text)
        geom = visual.find("geometry")
        if geom is None:
            continue
        mesh = geom.find("mesh")
        if mesh is None:
            continue
        uri_el = mesh.find("uri")
        if uri_el is None or not uri_el.text:
            continue
        mesh_uri = uri_el.text.strip()
        scale_el = mesh.find("scale")
        if scale_el is not None and scale_el.text:
            scale_vals = [float(v) for v in scale_el.text.split() if v]
            if len(scale_vals) == 3:
                mesh_scale = np.array(scale_vals, dtype=float)
        break

    if mesh_uri is None:
        raise ValueError(f"No mesh URI found in {sdf_path}")

    mesh_path = _resolve_mesh_resource(model_dir, mesh_uri)
    if not os.path.isabs(mesh_path):
        mesh_path = os.path.abspath(mesh_path)

    if not os.path.exists(mesh_path):
        raise FileNotFoundError(f"Mesh file not found: {mesh_path}")

    resource = f"file://{mesh_path}"
    xyz_offset = visual_pose[:3].astype(float)
    rpy_offset = visual_pose[3:].astype(float)

    return MeshConfig(
        resource=resource,
        scale=mesh_scale,
        rpy_offset=rpy_offset,
        xyz_offset=xyz_offset,
    )


class VtolRvizVisualizer(Node):
    def __init__(self) -> None:
        super().__init__("vtol_rviz_visualizer")

        self.declare_parameter("px4_instances", "")
        self.declare_parameter("num_robots", 1)
        self.declare_parameter("frame_id", "map")
        self.declare_parameter("publish_rate_hz", 30.0)
        self.declare_parameter("marker_topic", "/vtol_viz/markers")
        self.declare_parameter("xy_topic", "hedac/map_position")
        self.declare_parameter("vlp_topic", "/fmu/out/vehicle_local_position")
        self.declare_parameter("odom_topic", "/fmu/out/vehicle_odometry")
        self.declare_parameter("att_topic", "/fmu/out/vehicle_attitude")
        self.declare_parameter("orientation_source", "vehicle_odometry")
        self.declare_parameter("quat_order", "wxyz")
        self.declare_parameter(
            "model_dir",
            "/opt/PX4-Autopilot/Tools/simulation/gz/models/standard_vtol",
        )
        self.declare_parameter("model_sdf", "model.sdf")
        self.declare_parameter("mesh_scale", [1.0, 1.0, 1.0])
        self.declare_parameter("mesh_xyz_offset", [0.0, 0.0, 0.0])
        self.declare_parameter("mesh_rpy_offset", [0.0, 0.0, 0.0])
        self.declare_parameter("trail_topic", "/vtol_viz/trails")
        self.declare_parameter("trail_enable", True)
        self.declare_parameter("trail_z_mode", "altitude")
        self.declare_parameter("trail_max_points", 2000)
        self.declare_parameter("trail_min_dist", 0.25)
        self.declare_parameter("trail_width", 0.25)
        self.declare_parameter("trail_alpha", 0.9)

        n = int(self.get_parameter("num_robots").value or 1)
        raw_instances = str(self.get_parameter("px4_instances").value or "")
        self.instances = _parse_instances(raw_instances, n)

        self.frame_id = str(self.get_parameter("frame_id").value or "map")
        self.orientation_source = str(
            self.get_parameter("orientation_source").value or "vehicle_odometry"
        )
        self.quat_order = str(self.get_parameter("quat_order").value or "wxyz")

        self.trail_enable = bool(self.get_parameter("trail_enable").value)
        self.trail_z_mode = str(self.get_parameter("trail_z_mode").value or "altitude")
        if self.trail_z_mode not in ("altitude", "ground"):
            self.get_logger().warn(
                f"Invalid trail_z_mode '{self.trail_z_mode}', defaulting to 'altitude'"
            )
            self.trail_z_mode = "altitude"
        self.trail_max_points = int(
            self.get_parameter("trail_max_points").value or 2000
        )
        self.trail_min_dist = float(self.get_parameter("trail_min_dist").value or 0.25)
        self.trail_width = float(self.get_parameter("trail_width").value or 0.25)
        self.trail_alpha = float(self.get_parameter("trail_alpha").value or 0.9)

        model_dir = str(
            self.get_parameter("model_dir").value
            or "/opt/PX4-Autopilot/Tools/simulation/gz/models/standard_vtol"
        )
        model_sdf = str(self.get_parameter("model_sdf").value or "model.sdf")
        self.mesh_config = _read_mesh_from_sdf(model_dir, model_sdf)

        scale_override = np.array(
            self.get_parameter("mesh_scale").value or [1.0, 1.0, 1.0], dtype=float
        )
        xyz_override = np.array(
            self.get_parameter("mesh_xyz_offset").value or [0.0, 0.0, 0.0],
            dtype=float,
        )
        rpy_override = np.array(
            self.get_parameter("mesh_rpy_offset").value or [0.0, 0.0, 0.0],
            dtype=float,
        )
        self.mesh_config.scale *= scale_override
        self.mesh_config.xyz_offset += xyz_override
        self.mesh_config.rpy_offset += rpy_override

        self.states: dict[int, InstanceState] = {
            inst: InstanceState() for inst in self.instances
        }
        self.trails: dict[int, list[np.ndarray]] = {inst: [] for inst in self.instances}

        px4_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        pos_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        xy_topic = str(self.get_parameter("xy_topic").value or "hedac/map_position")
        vlp_topic = str(
            self.get_parameter("vlp_topic").value or "/fmu/out/vehicle_local_position"
        )
        odom_topic = str(
            self.get_parameter("odom_topic").value or "/fmu/out/vehicle_odometry"
        )
        att_topic = str(
            self.get_parameter("att_topic").value or "/fmu/out/vehicle_attitude"
        )

        for inst in self.instances:
            prefix = "" if inst == 0 else f"/px4_{inst}"
            self.create_subscription(
                Float32MultiArray,
                _topic_with_prefix(prefix, xy_topic),
                self._make_xy_cb(inst),
                pos_qos,
            )
            self.create_subscription(
                VehicleLocalPosition,
                _topic_with_prefix(prefix, vlp_topic),
                self._make_vlp_cb(inst),
                px4_qos,
            )
            self.create_subscription(
                VehicleOdometry,
                _topic_with_prefix(prefix, odom_topic),
                self._make_odom_cb(inst),
                px4_qos,
            )
            self.create_subscription(
                VehicleAttitude,
                _topic_with_prefix(prefix, att_topic),
                self._make_att_cb(inst),
                px4_qos,
            )

        marker_topic = str(
            self.get_parameter("marker_topic").value or "/vtol_viz/markers"
        )
        self.marker_pub = self.create_publisher(MarkerArray, marker_topic, 10)
        trail_topic = str(self.get_parameter("trail_topic").value or "/vtol_viz/trails")
        self.trail_pub = self.create_publisher(MarkerArray, trail_topic, 10)

        publish_rate_hz = float(self.get_parameter("publish_rate_hz").value or 30.0)
        if publish_rate_hz <= 0.0:
            publish_rate_hz = 30.0
        self.timer = self.create_timer(1.0 / publish_rate_hz, self._publish_markers)

        self.get_logger().info(
            f"VTOL RViz visualizer: instances={self.instances}, mesh={self.mesh_config.resource}"
        )

    def _make_xy_cb(self, inst: int):
        def cb(msg: Float32MultiArray) -> None:
            if len(msg.data) < 2:
                return
            north = float(msg.data[0])
            east = float(msg.data[1])
            self.states[inst].map_xy = np.array([north, east], dtype=float)

        return cb

    def _make_vlp_cb(self, inst: int):
        def cb(msg: VehicleLocalPosition) -> None:
            z_val = float(msg.z)
            if math.isfinite(z_val):
                self.states[inst].z_up = -z_val
            heading = float(msg.heading)
            if math.isfinite(heading):
                self.states[inst].heading_ned = heading

        return cb

    def _make_odom_cb(self, inst: int):
        def cb(msg: VehicleOdometry) -> None:
            quat = self._extract_quat(msg.q)
            if quat is not None:
                self.states[inst].quat_odom_ned_frd = quat

        return cb

    def _make_att_cb(self, inst: int):
        def cb(msg: VehicleAttitude) -> None:
            quat = self._extract_quat(msg.q)
            if quat is not None:
                self.states[inst].quat_att_ned_frd = quat

        return cb

    def _extract_quat(self, q_msg) -> Optional[np.ndarray]:
        if q_msg is None:
            return None
        q = [float(v) for v in q_msg]
        if len(q) != 4:
            return None
        if self.quat_order == "xyzw":
            qx, qy, qz, qw = q
            quat = np.array([qw, qx, qy, qz], dtype=float)
        else:
            qw, qx, qy, qz = q
            quat = np.array([qw, qx, qy, qz], dtype=float)
        if not np.all(np.isfinite(quat)):
            return None
        norm = np.linalg.norm(quat)
        if norm == 0.0:
            return None
        return quat / norm

    def _compute_render_pose(
        self, state: InstanceState
    ) -> Optional[tuple[np.ndarray, np.ndarray]]:
        if state.map_xy is None or state.z_up is None:
            return None

        north, east = state.map_xy.tolist()
        quat = None
        if self.orientation_source == "vehicle_odometry":
            quat = state.quat_odom_ned_frd
            if quat is None:
                quat = state.quat_att_ned_frd
        elif self.orientation_source == "vehicle_attitude":
            quat = state.quat_att_ned_frd
            if quat is None:
                quat = state.quat_odom_ned_frd
        elif self.orientation_source == "heading":
            quat = None
        else:
            quat = (
                state.quat_odom_ned_frd
                if state.quat_odom_ned_frd is not None
                else state.quat_att_ned_frd
            )

        if quat is not None:
            quat_enu_flu = _convert_quat_ned_frd_to_enu_flu(quat)
            R_body = _quat_to_matrix(quat_enu_flu)
        else:
            heading = state.heading_ned
            if heading is None or not math.isfinite(heading):
                heading = 0.0
            yaw_enu = math.pi / 2.0 - heading
            R_body = _rpy_to_matrix(np.array([0.0, 0.0, yaw_enu], dtype=float))

        base_pos = np.array([east, north, state.z_up], dtype=float)
        offset_world = R_body @ self.mesh_config.xyz_offset
        render_pos = base_pos + offset_world
        return render_pos, R_body

    def _make_marker(self, inst: int, state: InstanceState, stamp) -> Optional[Marker]:
        render = self._compute_render_pose(state)
        if render is None:
            return None
        render_pos, R_body = render

        marker = Marker()
        marker.header.frame_id = self.frame_id
        marker.header.stamp = stamp
        marker.ns = "vtol_mesh"
        marker.id = inst
        marker.type = Marker.MESH_RESOURCE
        marker.action = Marker.ADD
        marker.mesh_resource = self.mesh_config.resource
        marker.mesh_use_embedded_materials = True
        marker.scale.x = float(self.mesh_config.scale[0])
        marker.scale.y = float(self.mesh_config.scale[1])
        marker.scale.z = float(self.mesh_config.scale[2])

        R_offset = _rpy_to_matrix(self.mesh_config.rpy_offset)
        quat_final = _matrix_to_quat(R_body @ R_offset)

        marker.pose.position.x = float(render_pos[0])
        marker.pose.position.y = float(render_pos[1])
        marker.pose.position.z = float(render_pos[2])

        marker.color.r = 1.0
        marker.color.g = 1.0
        marker.color.b = 1.0
        marker.color.a = 1.0

        marker.pose.orientation = Quaternion(
            x=float(quat_final[1]),
            y=float(quat_final[2]),
            z=float(quat_final[3]),
            w=float(quat_final[0]),
        )

        self.get_logger().info(
            f"Instance {inst}: pos=({marker.pose.position.x:.2f}, {marker.pose.position.y:.2f}, {marker.pose.position.z:.2f}), "
            f"quat=({marker.pose.orientation.w:.3f}, {marker.pose.orientation.x:.3f}, {marker.pose.orientation.y:.3f}, {marker.pose.orientation.z:.3f})"
        )

        return marker

    def _trail_color(self, inst: int) -> tuple[float, float, float]:
        palette = [
            (0.12, 0.47, 0.71),
            (1.00, 0.50, 0.05),
            (0.17, 0.63, 0.17),
            (0.84, 0.15, 0.16),
            (0.58, 0.40, 0.74),
            (0.55, 0.34, 0.29),
            (0.89, 0.47, 0.76),
            (0.50, 0.50, 0.50),
        ]
        return palette[inst % len(palette)]

    def _update_trail(self, inst: int, state: InstanceState) -> None:
        if not self.trail_enable:
            return
        render = self._compute_render_pose(state)
        if render is None:
            return
        render_pos, _ = render
        if self.trail_z_mode == "ground":
            render_pos = np.array([render_pos[0], render_pos[1], 0.0], dtype=float)
        point = render_pos

        trail = self.trails.get(inst)
        if trail is None:
            trail = []
            self.trails[inst] = trail
        if trail:
            last = trail[-1]
            dist = float(np.linalg.norm(point - last))
            if dist < self.trail_min_dist:
                return
        trail.append(point)
        if self.trail_max_points > 0 and len(trail) > self.trail_max_points:
            del trail[0 : len(trail) - self.trail_max_points]

    def _make_trail_marker(self, inst: int, stamp) -> Optional[Marker]:
        if not self.trail_enable:
            return None
        trail = self.trails.get(inst, [])
        if len(trail) < 2:
            return None

        marker = Marker()
        marker.header.frame_id = self.frame_id
        marker.header.stamp = stamp
        marker.ns = "vtol_trail"
        marker.id = inst
        marker.type = Marker.LINE_STRIP
        marker.action = Marker.ADD
        marker.scale.x = float(self.trail_width)
        r, g, b = self._trail_color(inst)
        marker.color.r = float(r)
        marker.color.g = float(g)
        marker.color.b = float(b)
        marker.color.a = float(self.trail_alpha)

        marker.points = [
            Point(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in trail
        ]
        return marker

    def _publish_markers(self) -> None:
        now = self.get_clock().now().to_msg()
        array = MarkerArray()
        trail_array = MarkerArray()
        for inst, state in self.states.items():
            marker = self._make_marker(inst, state, now)
            if marker is not None:
                array.markers.append(marker)
            self._update_trail(inst, state)
            trail_marker = self._make_trail_marker(inst, now)
            if trail_marker is not None:
                trail_array.markers.append(trail_marker)
        if array.markers:
            self.marker_pub.publish(array)
        if trail_array.markers:
            self.trail_pub.publish(trail_array)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = VtolRvizVisualizer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
