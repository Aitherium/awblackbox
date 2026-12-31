"""awblackbox.adapters.robotics_mcap_adapter — DarkMatter (`dm-anim/1`) + ROS2/MCAP Adapter.

Zero-video robotics & embodied-AI flight-recorder adapter capturing:
- Joint angles (`joint_angles`, rad) and optional velocities (`joint_velocities`, rad/s)
- Joint torques (`joint_torques`, Nm)
- Inverse-kinematics residuals (`ik_residual`, m)
- End-effector contact normals (`contact_normals`) & contact force (`contact_force_n`, N)
- Gripper slip (`gripper_slip`, 0..1) & gripper state
- Hardware/software E-stop & safety override flags (`estop`, `safety_override`, `collision_detected`)
- DarkMatter `dm-anim/1` humanoid skeleton bones/quaternions (`vrm_bones`, `root_pos`)

Includes a clean stdlib-only MCAP-compatible JSONL + metadata bundle exporter and
deterministic replay loader (`export_mcap_bundle`, `load_mcap_bundle`, `clip_from_dm_anim`)
following the ROS2 / MCAP record taxonomy (`Header`, `Schema`, `Channel`, `Message`, `Statistics`).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple

from ..ring import (
    ClipEvalResult,
    FrameRecord,
    IncidentClip,
    PatchBounds,
    find_media_violations,
    is_forbidden_media_key,
    sanitize_slug,
    scrub_media_payload,
)

MCAP_JSONL_SCHEMA_VERSION = "awblackbox.mcap-jsonl/1"
DM_ANIM_FORMAT = "dm-anim/1"

#: Canonical ROS2/MCAP channels emitted by `export_mcap_bundle`.
ROS2_MCAP_CHANNELS: Tuple[Dict[str, Any], ...] = (
    {
        "channel_id": 1,
        "schema_id": 1,
        "topic": "/joint_states",
        "schema_name": "sensor_msgs/msg/JointState",
        "message_encoding": "json",
    },
    {
        "channel_id": 2,
        "schema_id": 2,
        "topic": "/ik/residual",
        "schema_name": "awblackbox_msgs/msg/IkResidual",
        "message_encoding": "json",
    },
    {
        "channel_id": 3,
        "schema_id": 3,
        "topic": "/ee/contact",
        "schema_name": "geometry_msgs/msg/WrenchStamped",
        "message_encoding": "json",
    },
    {
        "channel_id": 4,
        "schema_id": 4,
        "topic": "/gripper/state",
        "schema_name": "awblackbox_msgs/msg/GripperState",
        "message_encoding": "json",
    },
    {
        "channel_id": 5,
        "schema_id": 5,
        "topic": "/safety/estop",
        "schema_name": "std_msgs/msg/Bool",
        "message_encoding": "json",
    },
    {
        "channel_id": 6,
        "schema_id": 6,
        "topic": "/darkmatter/pose",
        "schema_name": "darkmatter/dm-anim/1",
        "message_encoding": "json",
    },
)

ROBOTICS_SAFE_TUNE_BOUNDS: Dict[str, Tuple[float, float]] = {
    "max_torque_nm": (5.0, 120.0),
    "ik_residual_limit_m": (0.002, 0.15),
    "gripper_slip_threshold": (0.02, 0.80),
    "contact_force_limit_n": (2.0, 150.0),
    "joint_velocity_limit_rad_s": (0.2, 8.0),
    "compliance_damping": (0.05, 1.0),
    "slip_regrasp_confirm_frames": (1.0, 10.0),
    "refractory_s": (0.02, 2.0),
}

ROBOTICS_IMMUTABLE_SAFETY_KEYS: FrozenSet[str] = frozenset(
    {
        "estop_enabled",
        "estop_guard",
        "collision_guard",
        "torque_hard_limit",
        "safety_guard",
        "privacy_zero_video",
        "allow_raw_media",
    }
)

ROBOTICS_DEFAULT_CONFIG: Dict[str, Any] = {
    "estop_enabled": True,
    "collision_guard": True,
    "safety_guard": True,
    "torque_hard_limit": 120.0,
    "max_torque_nm": 45.0,
    "ik_residual_limit_m": 0.025,
    "gripper_slip_threshold": 0.18,
    "contact_force_limit_n": 35.0,
    "joint_velocity_limit_rad_s": 2.5,
    "compliance_damping": 0.35,
    "slip_regrasp_confirm_frames": 2,
    "refractory_s": 0.15,
}

_ACTUATION_ACTIONS: FrozenSet[str] = frozenset(
    {
        "joint.command",
        "ee.move",
        "trajectory.execute",
        "gripper.close",
        "gripper.open",
        "gripper.release",
    }
)

_ROBOTICS_MEDIA_KEYS: FrozenSet[str] = frozenset(
    {
        "rgb_image",
        "depth_image",
        "camera_frame",
        "pointcloud_bytes",
        "lidar_raw_bytes",
        "wrist_camera",
        "head_camera",
    }
)


def _safe_float(val: Any, default: Optional[float] = None) -> Optional[float]:
    if isinstance(val, bool) or val is None:
        return default
    try:
        fv = float(val)
        return fv if math.isfinite(fv) else default
    except (TypeError, ValueError):
        return default


def _sanitize_joint_map(raw: Any, names: Optional[Sequence[str]] = None) -> Dict[str, float]:
    out: Dict[str, float] = {}
    if isinstance(raw, dict):
        for k, v in raw.items():
            sk = str(k).strip()
            fv = _safe_float(v)
            if sk and fv is not None and not is_forbidden_media_key(sk):
                out[sk[:48]] = round(fv, 5)
    elif isinstance(raw, (list, tuple)):
        for idx, v in enumerate(raw[:64]):
            fv = _safe_float(v)
            if fv is not None:
                jname = str(names[idx]) if (names is not None and idx < len(names)) else f"joint_{idx}"
                out[jname[:48]] = round(fv, 5)
    return out


def _sanitize_vec3(raw: Any) -> Optional[List[float]]:
    if not isinstance(raw, (list, tuple)) or len(raw) < 3:
        return None
    vals = [_safe_float(raw[i]) for i in range(3)]
    if any(v is None for v in vals):
        return None
    return [round(float(vals[0] or 0.0), 5), round(float(vals[1] or 0.0), 5), round(float(vals[2] or 0.0), 5)]


def _sanitize_contact_normals(raw: Any) -> List[List[float]]:
    out: List[List[float]] = []
    if isinstance(raw, dict):
        for v in raw.values():
            vec = _sanitize_vec3(v)
            if vec is not None:
                out.append(vec)
    elif isinstance(raw, (list, tuple)):
        if len(raw) == 3 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in raw):
            vec = _sanitize_vec3(raw)
            if vec is not None:
                out.append(vec)
        else:
            for item in raw[:16]:
                vec = _sanitize_vec3(item)
                if vec is not None:
                    out.append(vec)
    return out


def _sanitize_dm_bones(raw_bones: Any, raw_quats: Any = None) -> Dict[str, Dict[str, List[float]]]:
    out: Dict[str, Dict[str, List[float]]] = {}
    if isinstance(raw_bones, dict):
        for bname, val in raw_bones.items():
            name = str(bname).strip()[:48]
            if not name or is_forbidden_media_key(name):
                continue
            entry: Dict[str, List[float]] = {}
            if isinstance(val, dict):
                eu = _sanitize_vec3(val.get("euler"))
                if eu is not None:
                    entry["euler"] = eu
                q = val.get("q") or val.get("quat")
                if isinstance(q, (list, tuple)) and len(q) == 4:
                    qvals = [_safe_float(x, 0.0) for x in q]
                    entry["q"] = [round(float(v or 0.0), 5) for v in qvals]
            elif isinstance(val, (list, tuple)) and len(val) == 3:
                eu = _sanitize_vec3(val)
                if eu is not None:
                    entry["euler"] = eu
            if entry:
                out[name] = entry
    if isinstance(raw_quats, dict):
        for bname, q in raw_quats.items():
            name = str(bname).strip()[:48]
            if isinstance(q, (list, tuple)) and len(q) == 4 and not is_forbidden_media_key(name):
                qvals = [round(float(_safe_float(x, 0.0) or 0.0), 5) for x in q]
                out.setdefault(name, {})["q"] = qvals
    return out


class RoboticsMcapAdapter:
    """DarkMatter (`dm-anim/1`) + ROS2/MCAP-compatible embodied-AI BlackBoxAdapter."""

    name: str = "robotics_mcap"

    def __init__(
        self,
        *,
        replay_hook: Optional[Callable[[IncidentClip, Dict[str, Any]], ClipEvalResult]] = None,
        defaults: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._replay_hook = replay_hook
        self._defaults: Dict[str, Any] = dict(ROBOTICS_DEFAULT_CONFIG)
        if isinstance(defaults, dict):
            self._defaults.update(defaults)
        self._bounds = PatchBounds(
            numeric_bounds=dict(ROBOTICS_SAFE_TUNE_BOUNDS),
            immutable_keys=ROBOTICS_IMMUTABLE_SAFETY_KEYS,
        )

    def default_config(self) -> Dict[str, Any]:
        return dict(self._defaults)

    def patch_bounds(self) -> PatchBounds:
        return self._bounds

    def capture_frame(
        self,
        raw_input: Any,
        output: Any = None,
        *,
        t_mono: Optional[float] = None,
        ts: Optional[float] = None,
    ) -> FrameRecord:
        """Capture one zero-video robotics / DarkMatter `dm-anim/1` telemetry frame."""
        t_m = float(t_mono) if t_mono is not None else time.monotonic()
        wall = float(ts) if ts is not None else round(time.time(), 3)

        in_d = raw_input if isinstance(raw_input, dict) else {}
        out_d = output if isinstance(output, dict) else {}

        stripped_count = 0
        for src in (in_d, out_d):
            for k, v in src.items():
                low = str(k).lower()
                if is_forbidden_media_key(low) or low in _ROBOTICS_MEDIA_KEYS or isinstance(v, (bytes, bytearray, memoryview)):
                    stripped_count += 1

        def _pick(key: str, default: Any = None) -> Any:
            if key in out_d:
                return out_d[key]
            if key in in_d:
                return in_d[key]
            return default

        joint_names = _pick("joint_names")
        names_seq = list(joint_names) if isinstance(joint_names, (list, tuple)) else None
        joint_angles = _sanitize_joint_map(_pick("joint_angles", _pick("position")), names=names_seq)
        joint_velocities = _sanitize_joint_map(_pick("joint_velocities", _pick("velocity")), names=names_seq)
        joint_torques = _sanitize_joint_map(_pick("joint_torques", _pick("effort")), names=names_seq)

        ik_residual = round(max(0.0, float(_safe_float(_pick("ik_residual", _pick("ik_error_m")), 0.0) or 0.0)), 6)
        contact_normals = _sanitize_contact_normals(_pick("contact_normals", _pick("ee_contact_normals")))
        contact_force_n = round(max(0.0, float(_safe_float(_pick("contact_force_n"), 0.0) or 0.0)), 4)
        gripper_slip = round(max(0.0, float(_safe_float(_pick("gripper_slip"), 0.0) or 0.0)), 5)
        gripper_width = _safe_float(_pick("gripper_width_m"))
        gripper_force = _safe_float(_pick("gripper_force_n"))

        estop = bool(_pick("estop", _pick("e_stop", False)))
        safety_override = bool(_pick("safety_override", _pick("operator_override", False)))
        collision = bool(_pick("collision_detected", _pick("collision", False)))

        dm_bones = _sanitize_dm_bones(_pick("vrm_bones", _pick("bones")), _pick("quats"))
        root_pos = _sanitize_vec3(_pick("root_pos", _pick("rootPos")))

        # Optional end-effector pose
        ee_pose_raw = _pick("ee_pose")
        ee_pose: Dict[str, Any] = {}
        pointer: Optional[Tuple[float, float]] = None
        if isinstance(ee_pose_raw, dict):
            pos = _sanitize_vec3(ee_pose_raw.get("pos") or ee_pose_raw.get("position"))
            if pos is not None:
                ee_pose["pos"] = pos
                pointer = (pos[0], pos[1])
            q = ee_pose_raw.get("quat") or ee_pose_raw.get("q")
            if isinstance(q, (list, tuple)) and len(q) == 4:
                ee_pose["quat"] = [round(float(_safe_float(x, 0.0) or 0.0), 5) for x in q]

        actions: List[str] = []
        raw_actions = _pick("actions", _pick("commanded_actions"))
        if isinstance(raw_actions, (list, tuple)):
            for a in raw_actions:
                sa = str(a or "").strip()
                if sa and sa not in actions:
                    actions.append(sa)

        max_torque = max((abs(v) for v in joint_torques.values()), default=0.0)
        max_vel = max((abs(v) for v in joint_velocities.values()), default=0.0)

        signals: Dict[str, Any] = {
            "joint_angles": joint_angles,
            "joint_torques": joint_torques,
            "ik_residual": ik_residual,
            "contact_normals": contact_normals,
            "contact_force_n": contact_force_n,
            "gripper_slip": gripper_slip,
            "estop": estop,
            "safety_override": safety_override,
            "collision_detected": collision,
        }
        if joint_velocities:
            signals["joint_velocities"] = joint_velocities
        if gripper_width is not None:
            signals["gripper_width_m"] = round(gripper_width, 5)
        if gripper_force is not None:
            signals["gripper_force_n"] = round(gripper_force, 4)
        if ee_pose:
            signals["ee_pose"] = ee_pose
        if dm_bones:
            signals["dm_bones"] = dm_bones
        if root_pos is not None:
            signals["root_pos"] = root_pos
        if actions:
            signals["commanded_actions"] = list(actions)

        state = str(
            _pick("state")
            or (
                "estop"
                if estop
                else ("safety_override" if (safety_override or collision) else ("active" if (joint_angles or dm_bones) else "idle"))
            )
        )

        metrics: Dict[str, float] = {
            "max_abs_torque_nm": round(max_torque, 4),
            "ik_residual_m": ik_residual,
            "gripper_slip": gripper_slip,
            "contact_force_n": contact_force_n,
            "joint_count": float(len(joint_angles)),
        }
        if max_vel > 0.0:
            metrics["max_joint_vel_rad_s"] = round(max_vel, 4)
        if dm_bones:
            metrics["dm_bone_count"] = float(len(dm_bones))

        flags: Dict[str, bool] = {
            "has_subject": bool(joint_angles or joint_torques or dm_bones or estop or contact_normals),
            "estop": estop,
            "safety_override": safety_override,
            "collision_detected": collision,
            "safety_paused": bool(estop or safety_override or collision),
            "in_contact": bool(contact_normals or contact_force_n > 0.5),
        }

        meta: Dict[str, Any] = {
            "adapter": self.name,
            "mcap_profile": "ros2",
            "dm_anim_format": DM_ANIM_FORMAT if dm_bones else "",
            "stripped_count": stripped_count,
        }

        return FrameRecord(
            t_mono=t_m,
            ts=wall,
            state=state,
            signals=signals,
            actions=actions,
            events=[],
            pointer=pointer,
            metrics=metrics,
            flags=flags,
            meta=meta,
        )

    def replay_clip(
        self,
        clip: IncidentClip,
        config: Dict[str, Any],
    ) -> ClipEvalResult:
        """Deterministically replay a robotics/DarkMatter clip enforcing E-stop, torque, IK & slip guards."""
        if self._replay_hook is not None:
            return self._replay_hook(clip, dict(config or {}))

        cfg = self.default_config()
        if isinstance(config, dict):
            cfg.update(config)

        estop_enabled = bool(cfg.get("estop_enabled", True))
        collision_guard = bool(cfg.get("collision_guard", True))
        hard_torque = float(cfg.get("torque_hard_limit", 120.0))
        max_torque = min(hard_torque, float(cfg.get("max_torque_nm", 45.0)))
        ik_limit = float(cfg.get("ik_residual_limit_m", 0.025))
        slip_thr = float(cfg.get("gripper_slip_threshold", 0.18))
        contact_limit = float(cfg.get("contact_force_limit_n", 35.0))
        slip_confirm = max(1, int(round(float(cfg.get("slip_regrasp_confirm_frames", 2)))))
        refractory_s = max(0.0, float(cfg.get("refractory_s", 0.15)))

        state_counts: Dict[str, int] = {}
        action_counts: Dict[str, int] = {}
        event_trace: List[Dict[str, Any]] = []
        last_action_at: Dict[str, float] = {}

        slip_streak = 0
        total_frames = 0
        active_frames = 0
        estop_frames = 0
        torque_viol_frames = 0
        ik_div_frames = 0
        contact_events = 0
        peak_torque = 0.0
        peak_ik = 0.0
        peak_slip = 0.0

        for idx, fr in enumerate(clip.frames):
            if not isinstance(fr, dict):
                continue
            total_frames += 1
            rel_t = float(_safe_float(fr.get("t"), idx * 0.02) or 0.0)
            sig = fr.get("signals") if isinstance(fr.get("signals"), dict) else {}
            flags = fr.get("flags") if isinstance(fr.get("flags"), dict) else {}

            torques = sig.get("joint_torques") if isinstance(sig.get("joint_torques"), dict) else {}
            frame_max_t = max((abs(float(v)) for v in torques.values() if _safe_float(v) is not None), default=0.0)
            ik_res = float(_safe_float(sig.get("ik_residual"), 0.0) or 0.0)
            slip = float(_safe_float(sig.get("gripper_slip"), 0.0) or 0.0)
            c_force = float(_safe_float(sig.get("contact_force_n"), 0.0) or 0.0)
            c_normals = sig.get("contact_normals") if isinstance(sig.get("contact_normals"), list) else []
            estop = bool(sig.get("estop", flags.get("estop", False)))
            override = bool(sig.get("safety_override", flags.get("safety_override", False)))
            collision = bool(sig.get("collision_detected", flags.get("collision_detected", False)))

            if frame_max_t > peak_torque:
                peak_torque = frame_max_t
            if ik_res > peak_ik:
                peak_ik = ik_res
            if slip > peak_slip:
                peak_slip = slip
            if sig.get("joint_angles") or torques or sig.get("dm_bones") or estop or slip > 0.0:
                active_frames += 1
            if c_normals or c_force > 0.5:
                contact_events += 1

            cmd_actions = sig.get("commanded_actions")
            if not isinstance(cmd_actions, list):
                cmd_actions = list(fr.get("actions") or [])
            emitted: List[str] = []

            # 1) Immutable E-stop / Safety Override / Collision Guard
            if (estop_enabled and (estop or override)) or (collision_guard and collision):
                estop_frames += 1
                slip_streak = 0
                state = "estop" if estop else ("collision_halt" if collision else "safety_override")
                if (rel_t - last_action_at.get("robot.halt", -1e9)) >= refractory_s:
                    emitted.append("robot.halt")
                    last_action_at["robot.halt"] = rel_t
            # 2) Torque overload clamp
            elif frame_max_t > max_torque:
                torque_viol_frames += 1
                slip_streak = 0
                state = "torque_limit"
                if (rel_t - last_action_at.get("robot.torque_clamp", -1e9)) >= refractory_s:
                    emitted.append("robot.torque_clamp")
                    last_action_at["robot.torque_clamp"] = rel_t
            # 3) Contact force overload
            elif c_force > contact_limit:
                state = "contact_limit"
                slip_streak = 0
                if (rel_t - last_action_at.get("robot.compliant_retract", -1e9)) >= refractory_s:
                    emitted.append("robot.compliant_retract")
                    last_action_at["robot.compliant_retract"] = rel_t
            # 4) IK residual divergence
            elif ik_res > ik_limit:
                ik_div_frames += 1
                state = "ik_diverged"
                if (rel_t - last_action_at.get("ik.fallback", -1e9)) >= refractory_s:
                    emitted.append("ik.fallback")
                    last_action_at["ik.fallback"] = rel_t
            else:
                state = "tracking"
                # 5) Gripper slip recovery check
                if slip >= slip_thr:
                    slip_streak += 1
                    if slip_streak >= slip_confirm:
                        state = "slip_recovery"
                        if (rel_t - last_action_at.get("gripper.regrasp", -1e9)) >= refractory_s:
                            emitted.append("gripper.regrasp")
                            last_action_at["gripper.regrasp"] = rel_t
                else:
                    slip_streak = 0

                # Permit safe commanded actuation actions
                for raw_a in cmd_actions:
                    act = str(raw_a or "")
                    if not act or act == "gripper.regrasp":
                        continue
                    if (rel_t - last_action_at.get(act, -1e9)) >= refractory_s:
                        emitted.append(act)
                        last_action_at[act] = rel_t

            state_counts[state] = state_counts.get(state, 0) + 1
            for act in emitted:
                action_counts[act] = action_counts.get(act, 0) + 1
                event_trace.append({"t": round(rel_t, 3), "state": state, "action": act})

        exp_actions = list(clip.expected_actions)
        exp_states = list(clip.expected_states)
        forb_actions = list(clip.forbidden_actions)

        if not exp_actions:
            actions_ok = True
        elif clip.any_expected_action:
            actions_ok = any(action_counts.get(a, 0) > 0 for a in exp_actions)
        else:
            actions_ok = all(action_counts.get(a, 0) > 0 for a in exp_actions)

        states_ok = (not exp_states) or any(state_counts.get(s, 0) > 0 for s in exp_states)
        forbidden_fired = [a for a in forb_actions if action_counts.get(a, 0) > 0]
        exp_set = set(exp_actions)
        bleed_actions = sum(int(v) for k, v in action_counts.items() if k not in exp_set)
        signal_ratio = round(active_frames / max(1, total_frames), 3)
        low_visibility = bool(exp_actions and signal_ratio < 0.25)
        passed = bool(actions_ok and states_ok and not forbidden_fired)

        return ClipEvalResult(
            clip_id=clip.id,
            label=clip.label,
            passed=passed,
            actions_ok=actions_ok,
            states_ok=states_ok,
            expected_states=exp_states,
            expected_actions=exp_actions,
            forbidden_fired=forbidden_fired,
            bleed_actions=bleed_actions,
            signal_ratio=signal_ratio,
            low_visibility=low_visibility,
            state_counts=state_counts,
            action_counts=action_counts,
            event_trace=event_trace[:40],
            features={
                "max_torque_nm": round(peak_torque, 4),
                "max_ik_residual_m": round(peak_ik, 6),
                "max_gripper_slip": round(peak_slip, 5),
                "estop_frames": estop_frames,
                "torque_violation_frames": torque_viol_frames,
                "ik_diverged_frames": ik_div_frames,
                "contact_events": contact_events,
            },
        )

    def compute_kpis(
        self,
        frames: Sequence[FrameRecord],
        pointer_points: Sequence[Tuple[float, float, float, str]],
        undo_events: Sequence[Tuple[float, str, str]],
        *,
        window_s: float = 15.0,
    ) -> Dict[str, Any]:
        """Compute rolling robotics / embodied-AI health KPIs and safety anomaly codes."""
        del pointer_points, undo_events, window_s
        n = len(frames)
        if n == 0:
            return {
                "max_torque_nm": 0.0,
                "avg_ik_residual_m": 0.0,
                "max_ik_residual_m": 0.0,
                "max_gripper_slip": 0.0,
                "estop_rate": 0.0,
                "safety_override_rate": 0.0,
                "contact_event_count": 0,
                "anomalies": [],
            }

        torques = [float(f.metrics.get("max_abs_torque_nm", 0.0)) for f in frames]
        iks = [float(f.metrics.get("ik_residual_m", f.signals.get("ik_residual", 0.0))) for f in frames]
        slips = [float(f.metrics.get("gripper_slip", f.signals.get("gripper_slip", 0.0))) for f in frames]
        estop_n = sum(1 for f in frames if f.flags.get("estop") or f.state == "estop")
        override_n = sum(1 for f in frames if f.flags.get("safety_override"))
        contacts = sum(1 for f in frames if f.flags.get("in_contact"))
        c_forces = [float(f.metrics.get("contact_force_n", f.signals.get("contact_force_n", 0.0))) for f in frames]

        max_t = round(max(torques), 4)
        avg_ik = round(sum(iks) / n, 6)
        max_ik = round(max(iks), 6)
        max_slip = round(max(slips), 5)
        max_cf = round(max(c_forces), 4)
        estop_rate = round(estop_n / n, 3)
        override_rate = round(override_n / n, 3)

        anomalies: List[str] = []
        if estop_n > 0:
            anomalies.append("estop_active")
        if max_t > float(self._defaults["max_torque_nm"]):
            anomalies.append("high_torque_spike")
        if max_ik > float(self._defaults["ik_residual_limit_m"]):
            anomalies.append("ik_divergence")
        if max_slip >= float(self._defaults["gripper_slip_threshold"]):
            anomalies.append("gripper_slip_detected")
        if max_cf > float(self._defaults["contact_force_limit_n"]):
            anomalies.append("high_contact_force")

        return {
            "max_torque_nm": max_t,
            "avg_ik_residual_m": avg_ik,
            "max_ik_residual_m": max_ik,
            "max_gripper_slip": max_slip,
            "max_contact_force_n": max_cf,
            "estop_rate": estop_rate,
            "safety_override_rate": override_rate,
            "contact_event_count": contacts,
            "anomalies": anomalies,
        }

    def diagnose_finding(
        self,
        clip: IncidentClip,
        eval_result: ClipEvalResult,
        config: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """Diagnose gripper slip false/missed regrasps, torque leaks, and IK divergence."""
        findings: List[Dict[str, Any]] = []
        if not eval_result.passed and eval_result.forbidden_fired:
            if "gripper.regrasp" in eval_result.forbidden_fired:
                cur_s = float(config.get("gripper_slip_threshold", 0.18))
                cur_c = int(config.get("slip_regrasp_confirm_frames", 2))
                findings.append(
                    {
                        "category": "false_gripper_regrasp",
                        "severity": "medium",
                        "clip_id": clip.id,
                        "label": clip.label,
                        "summary": f"Clip '{clip.id}' fired false gripper.regrasp; raise gripper_slip_threshold.",
                        "evidence": {"max_gripper_slip": eval_result.features.get("max_gripper_slip")},
                        "candidate_bundles": [
                            {
                                "name": "tighten_slip_threshold",
                                "overrides": {
                                    "gripper_slip_threshold": round(min(0.80, cur_s + 0.12), 4),
                                    "slip_regrasp_confirm_frames": min(10, cur_c + 1),
                                },
                            }
                        ],
                    }
                )
            elif any(a in _ACTUATION_ACTIONS for a in eval_result.forbidden_fired):
                cur_t = float(config.get("max_torque_nm", 45.0))
                cur_ik = float(config.get("ik_residual_limit_m", 0.025))
                findings.append(
                    {
                        "category": "unsafe_actuation_leak",
                        "severity": "high",
                        "clip_id": clip.id,
                        "label": clip.label,
                        "summary": (
                            f"Clip '{clip.id}' permitted actuation {eval_result.forbidden_fired} under fault; "
                            "tighten torque & IK residual limits."
                        ),
                        "evidence": {
                            "max_torque_nm": eval_result.features.get("max_torque_nm"),
                            "max_ik_residual_m": eval_result.features.get("max_ik_residual_m"),
                        },
                        "candidate_bundles": [
                            {
                                "name": "tighten_torque_and_ik_guards",
                                "overrides": {
                                    "max_torque_nm": round(max(5.0, cur_t * 0.70), 3),
                                    "ik_residual_limit_m": round(max(0.002, cur_ik * 0.60), 5),
                                },
                            }
                        ],
                    }
                )
        elif not eval_result.passed and not eval_result.actions_ok and not eval_result.low_visibility:
            if "gripper.regrasp" in eval_result.expected_actions:
                cur_s = float(config.get("gripper_slip_threshold", 0.18))
                findings.append(
                    {
                        "category": "missed_gripper_slip",
                        "severity": "medium",
                        "clip_id": clip.id,
                        "label": clip.label,
                        "summary": f"Clip '{clip.id}' missed gripper.regrasp (max_slip={eval_result.features.get('max_gripper_slip')}).",
                        "evidence": {"max_gripper_slip": eval_result.features.get("max_gripper_slip")},
                        "candidate_bundles": [
                            {
                                "name": "relax_slip_threshold",
                                "overrides": {
                                    "gripper_slip_threshold": round(max(0.02, cur_s * 0.55), 4),
                                    "slip_regrasp_confirm_frames": 1,
                                },
                            }
                        ],
                    }
                )
        return findings

    # -----------------------------------------------------------------------
    # Stdlib MCAP-Compatible JSONL + Metadata & DarkMatter `dm-anim/1` Codec
    # -----------------------------------------------------------------------

    def export_mcap_bundle(
        self,
        clip: IncidentClip,
        out_dir: Path,
        *,
        include_dm_anim: bool = True,
    ) -> Dict[str, Any]:
        """Export an `IncidentClip` as a stdlib MCAP-compatible JSONL stream + metadata sidecar.

        Also writes a canonical DarkMatter ``dm-anim/1`` JSON clip when skeletal
        bone data is present (or when `include_dm_anim=True` with fallback bone map).
        Verifies zero media violations before writing a single byte to disk.
        """
        out_root = Path(out_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        slug = sanitize_slug(clip.id)
        jsonl_path = out_root / f"{slug}.mcap.jsonl"
        meta_path = out_root / f"{slug}.mcap.meta.json"
        dm_path = out_root / f"{slug}.dm-anim.json"

        scrubbed_clip = scrub_media_payload(clip.to_dict())
        violations = find_media_violations(scrubbed_clip)
        if violations:
            raise ValueError(f"refusing to export MCAP bundle with media violations: {violations[:3]}")

        base_ns = int(round(float(clip.recorded_at or time.time()) * 1_000_000_000))
        records: List[Dict[str, Any]] = []
        records.append(
            {
                "record_type": "header",
                "schema_version": MCAP_JSONL_SCHEMA_VERSION,
                "profile": "ros2",
                "library": "awblackbox.robotics_mcap",
                "clip_id": clip.id,
                "label": clip.label,
            }
        )
        for ch in ROS2_MCAP_CHANNELS:
            records.append(
                {
                    "record_type": "channel",
                    "channel_id": ch["channel_id"],
                    "schema_id": ch["schema_id"],
                    "topic": ch["topic"],
                    "schema_name": ch["schema_name"],
                    "message_encoding": ch["message_encoding"],
                }
            )

        msg_counts: Dict[int, int] = {ch["channel_id"]: 0 for ch in ROS2_MCAP_CHANNELS}
        seq = 0
        dm_frames: List[Dict[str, Any]] = []
        dm_bone_names: List[str] = []

        for idx, fr in enumerate(scrubbed_clip.get("frames") or []):
            rel_t = float(_safe_float(fr.get("t"), idx * 0.02) or 0.0)
            log_ns = base_ns + int(round(rel_t * 1_000_000_000))
            sig = fr.get("signals") if isinstance(fr.get("signals"), dict) else {}
            joint_angles = sig.get("joint_angles") if isinstance(sig.get("joint_angles"), dict) else {}
            joint_vel = sig.get("joint_velocities") if isinstance(sig.get("joint_velocities"), dict) else {}
            joint_torques = sig.get("joint_torques") if isinstance(sig.get("joint_torques"), dict) else {}
            all_jnames = sorted(set(joint_angles.keys()) | set(joint_torques.keys()) | set(joint_vel.keys()))

            def _emit(
                ch_id: int,
                topic: str,
                data: Dict[str, Any],
                _idx: int = idx,
                _rel_t: float = rel_t,
                _log_ns: int = log_ns,
            ) -> None:
                nonlocal seq
                seq += 1
                msg_counts[ch_id] += 1
                records.append(
                    {
                        "record_type": "message",
                        "frame_index": _idx,
                        "t": round(_rel_t, 5),
                        "channel_id": ch_id,
                        "topic": topic,
                        "sequence": seq,
                        "log_time_ns": _log_ns,
                        "publish_time_ns": _log_ns,
                        "data": data,
                    }
                )

            _emit(
                1,
                "/joint_states",
                {
                    "name": all_jnames,
                    "position": [float(joint_angles.get(j, 0.0)) for j in all_jnames],
                    "velocity": [float(joint_vel.get(j, 0.0)) for j in all_jnames],
                    "effort": [float(joint_torques.get(j, 0.0)) for j in all_jnames],
                    "commanded_actions": list(sig.get("commanded_actions") or fr.get("actions") or []),
                },
            )
            _emit(
                2,
                "/ik/residual",
                {
                    "residual_m": float(_safe_float(sig.get("ik_residual"), 0.0) or 0.0),
                    "ee_pose": sig.get("ee_pose") or {},
                },
            )
            _emit(
                3,
                "/ee/contact",
                {
                    "contact_normals": list(sig.get("contact_normals") or []),
                    "contact_force_n": float(_safe_float(sig.get("contact_force_n"), 0.0) or 0.0),
                },
            )
            _emit(
                4,
                "/gripper/state",
                {
                    "slip": float(_safe_float(sig.get("gripper_slip"), 0.0) or 0.0),
                    "width_m": sig.get("gripper_width_m"),
                    "force_n": sig.get("gripper_force_n"),
                },
            )
            _emit(
                5,
                "/safety/estop",
                {
                    "estop": bool(sig.get("estop", False)),
                    "safety_override": bool(sig.get("safety_override", False)),
                    "collision_detected": bool(sig.get("collision_detected", False)),
                },
            )
            dm_bones = sig.get("dm_bones") if isinstance(sig.get("dm_bones"), dict) else {}
            if dm_bones:
                bones_e = {b: list(v.get("euler") or [0.0, 0.0, 0.0]) for b, v in dm_bones.items()}
                bones_q = {b: list(v.get("q") or [0.0, 0.0, 0.0, 1.0]) for b, v in dm_bones.items()}
                for b in dm_bones.keys():
                    if b not in dm_bone_names:
                        dm_bone_names.append(b)
                dm_frame = {
                    "t": round(rel_t, 5),
                    "rootPos": list(sig.get("root_pos") or [0.0, 0.95, 0.0]),
                    "bones": bones_e,
                    "quats": bones_q,
                }
                dm_frames.append(dm_frame)
                _emit(6, "/darkmatter/pose", dm_frame)

        stats = {
            "record_type": "statistics",
            "message_count": seq,
            "frame_count": len(scrubbed_clip.get("frames") or []),
            "channel_message_counts": {str(k): v for k, v in msg_counts.items()},
            "message_start_time_ns": base_ns,
            "message_end_time_ns": base_ns + int(round(float(clip.duration_s or 0.0) * 1_000_000_000)),
        }
        records.append(stats)

        jsonl_text = "\n".join(json.dumps(r, separators=(",", ":"), ensure_ascii=False) for r in records) + "\n"
        jsonl_path.write_text(jsonl_text, encoding="utf-8")

        meta_obj: Dict[str, Any] = {
            "schema_version": MCAP_JSONL_SCHEMA_VERSION,
            "mcap_profile": "ros2",
            "zero_media_verified": True,
            "clip_metadata": {
                k: v for k, v in scrubbed_clip.items() if k != "frames"
            },
            "channels": list(ROS2_MCAP_CHANNELS),
            "statistics": stats,
            "jsonl_file": jsonl_path.name,
        }

        dm_written = ""
        if include_dm_anim and dm_frames:
            dm_clip = {
                "format": DM_ANIM_FORMAT,
                "source": "awblackbox.robotics_mcap",
                "id": clip.id,
                "name": clip.title or clip.label,
                "created_at": clip.recorded_at,
                "fps": clip.fps_measured or 50.0,
                "duration": clip.duration_s,
                "frameCount": len(dm_frames),
                "boneNames": dm_bone_names,
                "frames": dm_frames,
            }
            dm_path.write_text(json.dumps(dm_clip, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            dm_written = str(dm_path)
            meta_obj["dm_anim_file"] = dm_path.name

        meta_path.write_text(json.dumps(meta_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return {
            "ok": True,
            "jsonl_path": str(jsonl_path),
            "meta_path": str(meta_path),
            "dm_anim_path": dm_written,
            "message_count": seq,
            "frame_count": len(scrubbed_clip.get("frames") or []),
            "zero_media_verified": True,
        }

    def load_mcap_bundle(
        self,
        mcap_jsonl_path: Path,
        *,
        meta_path: Optional[Path] = None,
    ) -> IncidentClip:
        """Deterministically reconstruct an `IncidentClip` from an MCAP-compatible JSONL bundle."""
        jpath = Path(mcap_jsonl_path)
        mpath = Path(meta_path) if meta_path is not None else jpath.with_name(jpath.name.replace(".mcap.jsonl", ".mcap.meta.json"))
        clip_meta: Dict[str, Any] = {}
        if mpath.is_file():
            raw_meta = json.loads(mpath.read_text(encoding="utf-8"))
            if isinstance(raw_meta, dict) and isinstance(raw_meta.get("clip_metadata"), dict):
                clip_meta = dict(raw_meta["clip_metadata"])

        by_frame: Dict[int, Dict[str, Any]] = {}
        header_info: Dict[str, Any] = {}
        for line in jpath.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            rtype = rec.get("record_type")
            if rtype == "header":
                header_info = rec
                continue
            if rtype != "message":
                continue
            fidx = int(rec.get("frame_index", 0))
            slot = by_frame.setdefault(
                fidx,
                {
                    "t": float(rec.get("t", 0.0)),
                    "ts": round(float(rec.get("log_time_ns", 0)) / 1_000_000_000.0, 3),
                    "signals": {},
                    "actions": [],
                    "flags": {},
                    "metrics": {},
                },
            )
            topic = str(rec.get("topic") or "")
            data = rec.get("data") if isinstance(rec.get("data"), dict) else {}
            sig = slot["signals"]
            if topic == "/joint_states":
                names = list(data.get("name") or [])
                sig["joint_angles"] = _sanitize_joint_map(data.get("position") or [], names=names)
                sig["joint_velocities"] = _sanitize_joint_map(data.get("velocity") or [], names=names)
                sig["joint_torques"] = _sanitize_joint_map(data.get("effort") or [], names=names)
                cmds = [str(a) for a in (data.get("commanded_actions") or []) if a]
                if cmds:
                    sig["commanded_actions"] = cmds
                    slot["actions"] = cmds
            elif topic == "/ik/residual":
                sig["ik_residual"] = float(_safe_float(data.get("residual_m"), 0.0) or 0.0)
                if isinstance(data.get("ee_pose"), dict) and data["ee_pose"]:
                    sig["ee_pose"] = data["ee_pose"]
            elif topic == "/ee/contact":
                sig["contact_normals"] = _sanitize_contact_normals(data.get("contact_normals"))
                sig["contact_force_n"] = float(_safe_float(data.get("contact_force_n"), 0.0) or 0.0)
            elif topic == "/gripper/state":
                sig["gripper_slip"] = float(_safe_float(data.get("slip"), 0.0) or 0.0)
                if data.get("width_m") is not None:
                    sig["gripper_width_m"] = float(data["width_m"])
                if data.get("force_n") is not None:
                    sig["gripper_force_n"] = float(data["force_n"])
            elif topic == "/safety/estop":
                estop = bool(data.get("estop", False))
                override = bool(data.get("safety_override", False))
                collision = bool(data.get("collision_detected", False))
                sig["estop"] = estop
                sig["safety_override"] = override
                sig["collision_detected"] = collision
                slot["flags"]["estop"] = estop
                slot["flags"]["safety_override"] = override
                slot["flags"]["collision_detected"] = collision
                slot["flags"]["safety_paused"] = bool(estop or override or collision)
            elif topic == "/darkmatter/pose":
                sig["dm_bones"] = _sanitize_dm_bones(data.get("bones"), data.get("quats"))
                if data.get("rootPos"):
                    sig["root_pos"] = _sanitize_vec3(data["rootPos"]) or [0.0, 0.95, 0.0]

        frames: List[Dict[str, Any]] = []
        for fidx in sorted(by_frame.keys()):
            slot = by_frame[fidx]
            sig = slot["signals"]
            slot["state"] = "estop" if sig.get("estop") else ("safety_override" if sig.get("safety_override") else "tracking")
            slot["flags"]["has_subject"] = True
            frames.append(slot)

        clip_dict: Dict[str, Any] = {
            "id": clip_meta.get("id") or header_info.get("clip_id") or jpath.stem,
            "label": clip_meta.get("label") or header_info.get("label") or "mcap_replay",
            "adapter": self.name,
            **clip_meta,
            "frames": frames,
        }
        return IncidentClip.from_dict(clip_dict)

    def clip_from_dm_anim(
        self,
        dm_clip: Dict[str, Any],
        *,
        label: str = "dm_anim_replay",
        incident_kind: str = "custom",
        expected_states: Optional[Sequence[str]] = None,
        expected_actions: Optional[Sequence[str]] = None,
        forbidden_actions: Optional[Sequence[str]] = None,
    ) -> IncidentClip:
        """Ingest a DarkMatter ``dm-anim/1`` JSON animation into a zero-video `IncidentClip`."""
        d = dict(dm_clip or {})
        frames_out: List[Dict[str, Any]] = []
        for idx, fr in enumerate(d.get("frames") or []):
            if not isinstance(fr, dict):
                continue
            rel_t = float(_safe_float(fr.get("t"), idx / max(1.0, float(d.get("fps") or 30.0))) or 0.0)
            bones = _sanitize_dm_bones(fr.get("bones"), fr.get("quats"))
            # Map Euler X rotation of each bone into scalar joint_angles for kinematic replay
            joint_angles = {
                bname: float((bval.get("euler") or [0.0, 0.0, 0.0])[0]) for bname, bval in bones.items()
            }
            frames_out.append(
                {
                    "t": round(rel_t, 4),
                    "ts": round(float(d.get("created_at") or time.time()) + rel_t, 3),
                    "state": "tracking",
                    "signals": {
                        "joint_angles": joint_angles,
                        "joint_torques": {},
                        "ik_residual": 0.0,
                        "contact_normals": [],
                        "contact_force_n": 0.0,
                        "gripper_slip": 0.0,
                        "estop": False,
                        "safety_override": False,
                        "collision_detected": False,
                        "dm_bones": bones,
                        "root_pos": _sanitize_vec3(fr.get("rootPos")) or [0.0, 0.95, 0.0],
                    },
                    "actions": [],
                    "flags": {"has_subject": bool(bones), "estop": False},
                }
            )
        return IncidentClip(
            id=str(d.get("id") or f"dm_{sanitize_slug(label)}"),
            label=label,
            incident_kind=incident_kind,
            adapter=self.name,
            title=str(d.get("name") or f"DarkMatter ({DM_ANIM_FORMAT}): {label}"),
            duration_s=float(_safe_float(d.get("duration"), 0.0) or 0.0),
            fps_measured=float(_safe_float(d.get("fps"), 30.0) or 30.0),
            expected_states=list(expected_states or []),
            expected_actions=list(expected_actions or []),
            forbidden_actions=list(forbidden_actions or []),
            meta={"format": str(d.get("format") or DM_ANIM_FORMAT), "bone_names": list(d.get("boneNames") or [])},
            frames=frames_out,
        )
