"""awblackbox.adapters.awxr_adapter — Zero-Video `awxr` Spatial Perception Adapter.

Bridges `awxr` 21-point hand landmarks, 47-bone 360° VRM/DarkMatter pose,
face bounding box & depth, normalized cursor `(nx, ny)`, and negative user
undo signals (`Esc` / `Ctrl+Z` / cancel) into `awblackbox` `FrameRecord` and
`IncidentClip` structures with ZERO raw camera pixels or video bytes.

Includes:
- Strict zero-video scrubbing of raw camera frames, pixel arrays, and face crops.
- Deterministic shadow-replay evaluator implementing `awxr`'s face-touch guard,
  session raise gate, 21-point pinch/scroll/flick/point FSM, and cursor smoothing
  (plus an optional `replay_hook` to delegate directly to a live `awxr` FSM).
- Rolling passive KPI extraction and anomaly detection matching `awxr.camera.health_kpis`.
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple

from ..ring import (
    BlackBoxRing,
    ClipEvalResult,
    FrameRecord,
    IncidentClip,
    PatchBounds,
    compute_pointer_jitter,
    is_forbidden_media_key,
    scrub_media_payload,
)

# Canonical MediaPipe 21-point hand landmark indices
WRIST = 0
THUMB_CMC = 1
THUMB_MCP = 2
THUMB_IP = 3
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_PIP = 6
INDEX_DIP = 7
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_DIP = 11
MIDDLE_TIP = 12
RING_MCP = 13
RING_PIP = 14
RING_DIP = 15
RING_TIP = 16
PINKY_MCP = 17
PINKY_PIP = 18
PINKY_DIP = 19
PINKY_TIP = 20

# Canonical 47-bone 360° humanoid VRM / DarkMatter `dm-anim/1` skeleton:
# 17 body bones + 30 finger bones (15 left + 15 right).
VRM_BODY_BONES_17: Tuple[str, ...] = (
    "hips",
    "spine",
    "chest",
    "neck",
    "head",
    "leftUpperArm",
    "leftLowerArm",
    "leftHand",
    "rightUpperArm",
    "rightLowerArm",
    "rightHand",
    "leftUpperLeg",
    "leftLowerLeg",
    "leftFoot",
    "rightUpperLeg",
    "rightLowerLeg",
    "rightFoot",
)

VRM_FINGER_BONES_30: Tuple[str, ...] = tuple(
    f"{side}{finger}{seg}"
    for side in ("left", "right")
    for finger, segs in (
        ("Index", ("Proximal", "Intermediate", "Distal")),
        ("Middle", ("Proximal", "Intermediate", "Distal")),
        ("Ring", ("Proximal", "Intermediate", "Distal")),
        ("Little", ("Proximal", "Intermediate", "Distal")),
        ("Thumb", ("Metacarpal", "Proximal", "Distal")),
    )
    for seg in segs
)

VRM_POSE_47_BONES: Tuple[str, ...] = VRM_BODY_BONES_17 + VRM_FINGER_BONES_30
_VRM_POSE_47_SET: FrozenSet[str] = frozenset(VRM_POSE_47_BONES)

#: Exact safe numeric tuning bounds mirrored from `awxr.library._SAFE_TUNE_BOUNDS`.
AWXR_SAFE_TUNE_BOUNDS: Dict[str, Tuple[float, float]] = {
    "start_raise_y": (0.70, 0.96),
    "session_down_y": (0.76, 0.97),
    "rest_zone_y": (0.80, 0.98),
    "pose_confirm_s": (0.02, 0.16),
    "gesture_refractory_s": (0.12, 0.60),
    "scroll_after_click_refractory_s": (0.15, 0.65),
    "face_touch_depth_ratio": (0.48, 0.85),
    "face_touch_pad": (0.08, 0.30),
    "cam_zoom": (0.55, 1.80),
    "pointer_abs_x_margin": (0.04, 0.36),
    "pointer_abs_y_margin_top": (0.04, 0.55),
    "pointer_abs_y_max": (0.60, 0.96),
    "aim_smoothing_min_cutoff": (0.35, 2.50),
    "aim_smoothing_beta": (1.00, 8.00),
    "aim_settle_deadzone": (0.002, 0.025),
    "pointer_deadzone": (0.0008, 0.010),
    "pinch_down_ratio": (0.22, 0.44),
    "pinch_up_ratio": (0.36, 0.68),
    "pinch_2f_companion_ratio": (0.36, 0.68),
    "tap_max_s": (0.22, 0.55),
    "scroll_gain": (14.0, 110.0),
    "scroll_hold_rate": (0.15, 1.00),
    "open_hand_swipe_speed_pw_s": (0.90, 2.80),
    "three_finger_flick_speed_pw_s": (0.75, 2.40),
    "stage_flick_speed_pw_s": (0.60, 2.20),
}

AWXR_IMMUTABLE_SAFETY_KEYS: FrozenSet[str] = frozenset(
    {
        "face_touch_guard",
        "face_touch_enabled",
        "safety_guard",
        "privacy_zero_video",
        "zero_video",
        "allow_raw_media",
        "persist_video",
        "save_raw_frames",
    }
)

AWXR_DEFAULT_CONFIG: Dict[str, Any] = {
    "face_touch_guard": True,
    "privacy_zero_video": True,
    "start_raise_y": 0.84,
    "session_down_y": 0.90,
    "rest_zone_y": 0.92,
    "pose_confirm_s": 0.05,
    "gesture_refractory_s": 0.28,
    "scroll_after_click_refractory_s": 0.30,
    "face_touch_depth_ratio": 0.68,
    "face_touch_pad": 0.16,
    "cam_zoom": 1.0,
    "pointer_abs_x_margin": 0.16,
    "pointer_abs_y_margin_top": 0.14,
    "pointer_abs_y_max": 0.82,
    "aim_smoothing_min_cutoff": 1.10,
    "aim_smoothing_beta": 3.50,
    "aim_settle_deadzone": 0.006,
    "pointer_deadzone": 0.0025,
    "pinch_down_ratio": 0.32,
    "pinch_up_ratio": 0.48,
    "pinch_2f_companion_ratio": 0.46,
    "tap_max_s": 0.34,
    "scroll_gain": 48.0,
    "scroll_hold_rate": 0.45,
    "open_hand_swipe_speed_pw_s": 1.50,
    "three_finger_flick_speed_pw_s": 1.25,
    "stage_flick_speed_pw_s": 1.10,
}

_ALL_DESKTOP_FORBIDDEN: Tuple[str, ...] = (
    "pointer.move",
    "pointer.rel",
    "pointer.click",
    "pointer.dblclick",
    "pointer.rclick",
    "pointer.mclick",
    "pointer.down",
    "pointer.scroll",
    "workspace.next",
    "workspace.prev",
    "workspace.carry_left",
    "workspace.carry_right",
    "window.maximize",
    "window.minimize",
    "window.close",
    "stage.next",
    "stage.prev",
    "exec.preset",
)

_FACE_ALLOWLIST_KEYS: FrozenSet[str] = frozenset(
    {"detected", "facing", "yaw", "pitch", "roll", "box", "distance_m", "reason"}
)

_AWXR_EXTRA_FORBIDDEN_KEYS: FrozenSet[str] = frozenset(
    {
        "bgr_frame",
        "rgb_frame",
        "camera_frame",
        "cv2_frame",
        "depth_map",
        "face_crop",
        "hand_crop",
        "face_embedding",
        "biometric_template",
    }
)


def _enforce_pinch_hysteresis(patch: Dict[str, Any]) -> Dict[str, Any]:
    """Maintain >= 0.08 gap between `pinch_down_ratio` and `pinch_up_ratio`."""
    out = dict(patch)
    if "pinch_down_ratio" in out and "pinch_up_ratio" in out:
        down = float(out["pinch_down_ratio"])
        up = float(out["pinch_up_ratio"])
        if up <= down + 0.08:
            lo, hi = AWXR_SAFE_TUNE_BOUNDS["pinch_up_ratio"]
            out["pinch_up_ratio"] = round(max(lo, min(hi, down + 0.10)), 5)
    return out


def _safe_float(val: Any, default: Optional[float] = None) -> Optional[float]:
    if isinstance(val, bool) or val is None:
        return default
    try:
        fv = float(val)
        return fv if math.isfinite(fv) else default
    except (TypeError, ValueError):
        return default


def _sanitize_landmark_21(raw_lm: Any) -> Optional[List[List[float]]]:
    """Coerce a 21-point hand landmark sequence into clean finite `[x, y, z]` triples."""
    if not isinstance(raw_lm, (list, tuple)) or len(raw_lm) < 21:
        return None
    pts: List[List[float]] = []
    for item in raw_lm[:21]:
        if isinstance(item, dict):
            x = _safe_float(item.get("x"), 0.0)
            y = _safe_float(item.get("y"), 0.0)
            z = _safe_float(item.get("z"), 0.0)
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            x = _safe_float(item[0], 0.0)
            y = _safe_float(item[1], 0.0)
            z = _safe_float(item[2], 0.0) if len(item) >= 3 else 0.0
        else:
            return None
        pts.append([round(float(x or 0.0), 5), round(float(y or 0.0), 5), round(float(z or 0.0), 5)])
    return pts


def _sanitize_hands(raw_hands: Any) -> List[Dict[str, Any]]:
    """Extract only 21-point hand landmarks & handedness; drop any attached pixel crops."""
    if not isinstance(raw_hands, (list, tuple)):
        return []
    out: List[Dict[str, Any]] = []
    for idx, h in enumerate(raw_hands[:4]):
        if isinstance(h, dict):
            lm = _sanitize_landmark_21(h.get("lm") or h.get("landmarks") or h.get("pts"))
            if lm is None:
                continue
            entry: Dict[str, Any] = {
                "side": str(h.get("side") or h.get("handedness") or ("right" if idx == 0 else "left")).lower()[:12],
                "lm": lm,
            }
            score = _safe_float(h.get("score") or h.get("confidence"))
            if score is not None:
                entry["score"] = round(max(0.0, min(1.0, score)), 4)
            world_lm = _sanitize_landmark_21(h.get("world_lm") or h.get("world_landmarks"))
            if world_lm is not None:
                entry["world_lm"] = world_lm
            out.append(entry)
        elif isinstance(h, (list, tuple)):
            lm = _sanitize_landmark_21(h)
            if lm is not None:
                out.append({"side": "right" if idx == 0 else "left", "lm": lm})
    return out


def _sanitize_face(raw_face: Any) -> Dict[str, Any]:
    """Allowlist only geometric face telemetry (box, depth, Euler angles) — zero face images."""
    if not isinstance(raw_face, dict):
        return {}
    out: Dict[str, Any] = {}
    if "detected" in raw_face:
        out["detected"] = bool(raw_face["detected"])
    if "facing" in raw_face:
        out["facing"] = bool(raw_face["facing"])
    for key in ("yaw", "pitch", "roll", "distance_m"):
        fv = _safe_float(raw_face.get(key))
        if fv is not None:
            out[key] = round(fv, 4)
    raw_box = raw_face.get("box")
    if isinstance(raw_box, (list, tuple)) and len(raw_box) >= 4:
        box_vals = [_safe_float(raw_box[i], 0.0) for i in range(4)]
        out["box"] = [round(float(v or 0.0), 5) for v in box_vals]
        if "detected" not in out:
            out["detected"] = True
    if raw_face.get("reason") is not None:
        out["reason"] = str(raw_face["reason"])[:64]
    return out


def _sanitize_pose_47(raw_bones: Any) -> Dict[str, Dict[str, List[float]]]:
    """Sanitize 47-bone 360° VRM/DarkMatter pose into finite quaternion & Euler dicts."""
    if not isinstance(raw_bones, dict):
        return {}
    clean: Dict[str, Dict[str, List[float]]] = {}
    for bname, bval in raw_bones.items():
        name = str(bname)
        if is_forbidden_media_key(name) or name.lower() in _AWXR_EXTRA_FORBIDDEN_KEYS:
            continue
        if len(clean) >= 64 and name not in _VRM_POSE_47_SET:
            continue
        if isinstance(bval, dict):
            entry: Dict[str, List[float]] = {}
            raw_q = bval.get("q") or bval.get("quat")
            if isinstance(raw_q, (list, tuple)) and len(raw_q) == 4:
                entry["q"] = [round(float(_safe_float(v, 0.0) or 0.0), 5) for v in raw_q]
            raw_e = bval.get("euler") or bval.get("rot")
            if isinstance(raw_e, (list, tuple)) and len(raw_e) == 3:
                entry["euler"] = [round(float(_safe_float(v, 0.0) or 0.0), 5) for v in raw_e]
            if entry:
                clean[name] = entry
        elif isinstance(bval, (list, tuple)):
            if len(bval) == 4:
                clean[name] = {"q": [round(float(_safe_float(v, 0.0) or 0.0), 5) for v in bval]}
            elif len(bval) == 3:
                clean[name] = {"euler": [round(float(_safe_float(v, 0.0) or 0.0), 5) for v in bval]}
    return clean


def _dist2d(a: Sequence[float], b: Sequence[float]) -> float:
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


def _palm_width(lm: Sequence[Sequence[float]]) -> float:
    pw = _dist2d(lm[INDEX_MCP], lm[PINKY_MCP])
    if pw < 1e-4:
        pw = _dist2d(lm[WRIST], lm[MIDDLE_MCP])
    return max(1e-4, pw)


def _finger_extended(lm: Sequence[Sequence[float]], tip: int, pip: int, mcp: int) -> bool:
    """True when fingertip extends above PIP/MCP (smaller Y in camera coordinates) or away from wrist."""
    wrist = lm[WRIST]
    d_tip = _dist2d(lm[tip], wrist)
    d_pip = _dist2d(lm[pip], wrist)
    y_up = float(lm[tip][1]) < float(lm[pip][1]) - 0.012
    radial = d_tip > d_pip * 1.08
    return y_up or (radial and float(lm[tip][1]) <= float(lm[mcp][1]) + 0.02)


def _hand_overlaps_face(
    lm: Sequence[Sequence[float]],
    face: Dict[str, Any],
    *,
    pad: float,
    depth_ratio: float,
) -> bool:
    """Check whether hand landmarks enter the padded face box at face-touch depth."""
    box = face.get("box")
    if not isinstance(box, (list, tuple)) or len(box) < 4:
        return False
    x1, y1, x2, y2 = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
    # Support both [x1, y1, x2, y2] and [x, y, w, h] if x2 <= x1
    if x2 <= x1 or y2 <= y1:
        x2 = x1 + max(0.01, x2)
        y2 = y1 + max(0.01, y2)
    fw = max(0.02, x2 - x1)
    fh = max(0.02, y2 - y1)
    px = fw * pad
    py = fh * pad
    ex1, ey1, ex2, ey2 = x1 - px, y1 - py, x2 + px, y2 + py

    in_box = False
    for idx in (WRIST, INDEX_TIP, MIDDLE_TIP, THUMB_TIP, RING_TIP, INDEX_MCP):
        hx, hy = float(lm[idx][0]), float(lm[idx][1])
        if ex1 <= hx <= ex2 and ey1 <= hy <= ey2:
            in_box = True
            break
    if not in_box:
        return False

    pw = _palm_width(lm)
    # Closer hands have larger palm_width/face_width; hands near face sit around 0.45-0.95 of face width.
    # If palm is way smaller (far behind) or ratio is well below depth_ratio, allow pass-through unless
    # palm_to_face >= depth_ratio.
    palm_to_face = pw / fw
    return palm_to_face >= depth_ratio or (
        face.get("distance_m") is not None and float(face["distance_m"]) <= 0.85 and palm_to_face >= depth_ratio * 0.85
    )


def _extract_frame_hands_face(fr: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Any]]:
    """Read hands, face, and 47-bone pose from either awblackbox FrameRecord or native awxr clip frame."""
    signals = fr.get("signals") if isinstance(fr.get("signals"), dict) else {}
    raw_hands = signals.get("hands") if "hands" in signals else fr.get("hands")
    raw_face = signals.get("face") if "face" in signals else fr.get("face")
    raw_bones = (
        signals.get("vrm_bones")
        or signals.get("pose_47")
        or fr.get("vrm_bones")
        or fr.get("bones")
        or {}
    )
    return _sanitize_hands(raw_hands), _sanitize_face(raw_face), _sanitize_pose_47(raw_bones)


class AwxrAdapter:
    """Zero-video `awxr` spatial hand/pose/face/cursor BlackBoxAdapter."""

    name: str = "awxr"

    def __init__(
        self,
        *,
        replay_hook: Optional[Callable[[IncidentClip, Dict[str, Any]], ClipEvalResult]] = None,
        defaults: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._replay_hook = replay_hook
        self._defaults: Dict[str, Any] = dict(AWXR_DEFAULT_CONFIG)
        if isinstance(defaults, dict):
            self._defaults.update(defaults)
        self._bounds = PatchBounds(
            numeric_bounds=dict(AWXR_SAFE_TUNE_BOUNDS),
            immutable_keys=AWXR_IMMUTABLE_SAFETY_KEYS,
            invariants=(_enforce_pinch_hysteresis,),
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
        """Convert live `awxr` camera/array perception telemetry into a zero-video `FrameRecord`."""
        t_m = float(t_mono) if t_mono is not None else time.monotonic()
        wall = float(ts) if ts is not None else round(time.time(), 3)

        in_d = raw_input if isinstance(raw_input, dict) else {}
        out_d = output if isinstance(output, dict) else {}
        dbg = out_d.get("debug") if isinstance(out_d.get("debug"), dict) else (
            in_d.get("debug") if isinstance(in_d.get("debug"), dict) else {}
        )

        # Count stripped media keys for privacy auditability (never storing their names or bytes)
        stripped_audit: List[str] = []
        for src in (in_d, out_d):
            for k, v in src.items():
                low_k = str(k).lower()
                if is_forbidden_media_key(low_k) or low_k in _AWXR_EXTRA_FORBIDDEN_KEYS:
                    stripped_audit.append(low_k)
                elif isinstance(v, (bytes, bytearray, memoryview)):
                    stripped_audit.append(low_k)

        hands = _sanitize_hands(in_d.get("hands") if "hands" in in_d else out_d.get("hands"))
        face = _sanitize_face(in_d.get("face") if "face" in in_d else out_d.get("face"))
        vrm_bones = _sanitize_pose_47(
            in_d.get("vrm_bones")
            or in_d.get("pose_47")
            or in_d.get("bones")
            or out_d.get("vrm_bones")
            or out_d.get("pose_47")
            or {}
        )

        pose = str(
            out_d.get("pose")
            or out_d.get("state")
            or in_d.get("pose")
            or in_d.get("state")
            or ("none" if not hands and not vrm_bones else "idle")
        )

        actions: List[str] = []
        events: List[Dict[str, Any]] = []
        pointer: Optional[Tuple[float, float]] = None

        raw_events = out_d.get("events") if "events" in out_d else in_d.get("events")
        if isinstance(raw_events, (list, tuple)):
            for ev in raw_events:
                if not isinstance(ev, dict):
                    continue
                clean_ev = scrub_media_payload(ev)
                if not isinstance(clean_ev, dict):
                    continue
                events.append(clean_ev)
                act = str(clean_ev.get("action") or "")
                if act and act not in actions:
                    actions.append(act)
                if pointer is None and clean_ev.get("nx") is not None and clean_ev.get("ny") is not None:
                    nx = _safe_float(clean_ev.get("nx"))
                    ny = _safe_float(clean_ev.get("ny"))
                    if nx is not None and ny is not None:
                        pointer = (nx, ny)

        raw_actions = out_d.get("actions") if "actions" in out_d else in_d.get("actions")
        if isinstance(raw_actions, (list, tuple)):
            for a in raw_actions:
                sa = str(a or "")
                if sa and sa not in actions:
                    actions.append(sa)

        if pointer is None:
            for src in (out_d, in_d):
                raw_ptr = src.get("pointer") or src.get("cursor")
                if isinstance(raw_ptr, (list, tuple)) and len(raw_ptr) >= 2:
                    nx, ny = _safe_float(raw_ptr[0]), _safe_float(raw_ptr[1])
                    if nx is not None and ny is not None:
                        pointer = (nx, ny)
                        break
                elif isinstance(raw_ptr, dict) and raw_ptr.get("nx") is not None and raw_ptr.get("ny") is not None:
                    nx, ny = _safe_float(raw_ptr.get("nx")), _safe_float(raw_ptr.get("ny"))
                    if nx is not None and ny is not None:
                        pointer = (nx, ny)
                        break
                elif src.get("nx") is not None and src.get("ny") is not None:
                    nx, ny = _safe_float(src.get("nx")), _safe_float(src.get("ny"))
                    if nx is not None and ny is not None:
                        pointer = (nx, ny)
                        break

        metrics: Dict[str, float] = {}
        for key in ("luma", "luma_enh", "cam_zoom", "wide_canvas_pad", "fps"):
            fv = _safe_float(out_d.get(key, in_d.get(key)))
            if fv is not None:
                metrics[key] = round(fv, 4)

        pw = _safe_float(dbg.get("hand_palm_width", in_d.get("palm_width")))
        if pw is None and hands:
            pw = round(_palm_width(hands[0]["lm"]), 5)
        if pw is not None:
            metrics["palm_width"] = round(pw, 5)
        if face.get("distance_m") is not None:
            metrics["face_distance_m"] = float(face["distance_m"])
        if vrm_bones:
            metrics["bone_count"] = float(len(vrm_bones))
            metrics["pose_47_coverage"] = round(
                len(_VRM_POSE_47_SET.intersection(vrm_bones.keys())) / float(len(VRM_POSE_47_BONES)),
                4,
            )

        session_reason = str(dbg.get("session_reason") or out_d.get("session_reason") or in_d.get("session_reason") or "")
        face_touch = bool(dbg.get("face_touch") or out_d.get("face_touch") or in_d.get("face_touch") or pose == "face_touch")
        undo_sig = bool(in_d.get("undo") or in_d.get("undo_signal") or out_d.get("undo") or out_d.get("undo_signal"))
        stuck_standby = bool(
            hands
            and pose in ("standby", "resting")
            and session_reason in ("waiting_anchor_fist", "hand_below_raise", "hand_too_far", "hand_too_close")
        )

        flags: Dict[str, bool] = {
            "has_subject": bool(hands or vrm_bones),
            "face_touch": face_touch,
            "safety_paused": face_touch,
            "stuck_standby": stuck_standby,
            "has_pose_47": bool(vrm_bones),
            "undo_signal": undo_sig,
        }

        signals: Dict[str, Any] = {
            "hands": hands,
            "face": face,
        }
        if vrm_bones:
            signals["vrm_bones"] = vrm_bones
        if "root_pos" in in_d and isinstance(in_d["root_pos"], (list, tuple)) and len(in_d["root_pos"]) == 3:
            signals["root_pos"] = [round(float(_safe_float(v, 0.0) or 0.0), 5) for v in in_d["root_pos"]]

        meta: Dict[str, Any] = {
            "adapter": self.name,
            "hand_count": len(hands),
            "bone_count": len(vrm_bones),
            "media_stripped_count": len(stripped_audit),
        }
        if session_reason:
            meta["session_reason"] = session_reason
        if "mirror_x" in in_d:
            meta["mirror_x"] = bool(in_d["mirror_x"])
        if undo_sig:
            meta["undo_key"] = str(in_d.get("undo_key") or out_d.get("undo_key") or "undo")[:24]

        return FrameRecord(
            t_mono=t_m,
            ts=wall,
            state=pose,
            signals=signals,
            actions=actions,
            events=events,
            pointer=pointer,
            metrics=metrics,
            flags=flags,
            meta=meta,
        )

    def record_undo_signal(
        self,
        ring: BlackBoxRing,
        key: str = "Ctrl+Z",
        *,
        window_s: float = 3.0,
        t_mono: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Bridge an explicit `awxr` negative user feedback signal into `BlackBoxRing.undo_ring`."""
        return ring.record_undo(signal=str(key or "undo")[:24], window_s=window_s, t_mono=t_mono)

    def clip_from_awxr_dict(self, raw_clip: Dict[str, Any]) -> IncidentClip:
        """Convert a native `awxr.library` GestureLibrary clip dict into a scrubbed `IncidentClip`."""
        d = dict(raw_clip or {})
        frames_out: List[Dict[str, Any]] = []
        for idx, fr in enumerate(d.get("frames") or []):
            if not isinstance(fr, dict):
                continue
            rel_t = float(_safe_float(fr.get("t"), idx / 30.0) or 0.0)
            hands, face, bones = _extract_frame_hands_face(fr)
            sig: Dict[str, Any] = {"hands": hands, "face": face}
            if bones:
                sig["vrm_bones"] = bones
            metrics: Dict[str, float] = {}
            luma = _safe_float(fr.get("luma"))
            if luma is not None:
                metrics["luma"] = round(luma, 2)
            frames_out.append(
                {
                    "t": round(rel_t, 4),
                    "ts": float(_safe_float(fr.get("ts"), 0.0) or 0.0),
                    "state": str(fr.get("state") or fr.get("pose") or ("idle" if hands else "none")),
                    "signals": sig,
                    "actions": list(fr.get("actions") or []),
                    "metrics": metrics,
                    "flags": {"has_subject": bool(hands or bones)},
                }
            )
        meta = dict(d.get("meta") or {})
        for mk in ("use_session_gate", "mirror_x", "width", "height", "gesture_activation"):
            if mk in d:
                meta[mk] = d[mk]
        return IncidentClip(
            id=str(d.get("id") or ""),
            label=str(d.get("label") or "awxr_incident"),
            incident_kind=str(d.get("incident_kind") or "false_positive"),
            adapter=self.name,
            title=str(d.get("title") or ""),
            negative=bool(d.get("negative", False)),
            expected_label=str(d.get("expected_label") or ""),
            notes=str(d.get("notes") or ""),
            recorded_at=float(_safe_float(d.get("recorded_at"), time.time()) or time.time()),
            duration_s=float(_safe_float(d.get("duration_s"), 0.0) or 0.0),
            fps_measured=float(_safe_float(d.get("fps_measured"), 30.0) or 30.0),
            expected_states=list(d.get("expected_states") or d.get("expected_poses") or []),
            expected_actions=list(d.get("expected_actions") or []),
            forbidden_actions=list(d.get("forbidden_actions") or []),
            any_expected_action=bool(d.get("any_expected_action", False)),
            observed_states=dict(d.get("observed_states") or d.get("observed_poses") or {}),
            observed_actions=dict(d.get("observed_actions") or {}),
            config_snapshot=dict(d.get("config_snapshot") or {}),
            meta=meta,
            frames=frames_out,
        )

    def replay_clip(
        self,
        clip: IncidentClip,
        config: Dict[str, Any],
    ) -> ClipEvalResult:
        """Deterministically replay a zero-video `awxr` IncidentClip under `config`."""
        if self._replay_hook is not None:
            return self._replay_hook(clip, dict(config or {}))

        cfg = self.default_config()
        if isinstance(config, dict):
            cfg.update(config)

        # Immutable safety guard: face-touch protection is always enforced unless explicitly disabled
        # in an unsanitized test probe — note `sanitize_patch` strips `face_touch_guard`.
        face_touch_guard = bool(cfg.get("face_touch_guard", True))
        face_touch_pad = float(cfg.get("face_touch_pad", 0.16))
        face_touch_depth = float(cfg.get("face_touch_depth_ratio", 0.68))

        start_raise_y = float(cfg.get("start_raise_y", 0.84))
        rest_zone_y = float(cfg.get("rest_zone_y", 0.92))
        pose_confirm_s = max(0.0, float(cfg.get("pose_confirm_s", 0.05)))
        refractory_s = max(0.0, float(cfg.get("gesture_refractory_s", 0.28)))
        scroll_after_click_s = max(0.0, float(cfg.get("scroll_after_click_refractory_s", 0.30)))

        pinch_down = float(cfg.get("pinch_down_ratio", 0.32))
        pinch_up = max(pinch_down + 0.06, float(cfg.get("pinch_up_ratio", 0.48)))
        pinch_2f = float(cfg.get("pinch_2f_companion_ratio", 0.46))
        tap_max_s = float(cfg.get("tap_max_s", 0.34))
        three_f_speed = float(cfg.get("three_finger_flick_speed_pw_s", 1.25))

        x_margin = max(0.01, min(0.45, float(cfg.get("pointer_abs_x_margin", 0.16))))
        y_top = max(0.0, min(0.60, float(cfg.get("pointer_abs_y_margin_top", 0.14))))
        y_max = max(y_top + 0.10, min(0.99, float(cfg.get("pointer_abs_y_max", 0.82))))
        min_cutoff = max(0.20, float(cfg.get("aim_smoothing_min_cutoff", 1.10)))
        beta = max(0.50, float(cfg.get("aim_smoothing_beta", 3.50)))
        settle_dz = max(0.0, float(cfg.get("aim_settle_deadzone", 0.006)))
        ptr_dz = max(0.0, float(cfg.get("pointer_deadzone", 0.0025)))

        use_gate = bool(
            clip.meta.get("use_session_gate", False)
            or clip.label in ("idle_typing", "raise_start", "anchor_fist_start", "incident_false_positive")
        )
        session_active = not use_gate

        pose_counts: Dict[str, int] = {}
        action_counts: Dict[str, int] = {}
        event_trace: List[Dict[str, Any]] = []
        ptr_pts: List[Tuple[float, float, float, str]] = []

        pinch_active = False
        pinch_is_rclick = False
        pinch_started_at = -1e9
        pinch_drag_emitted = False
        pinch_confirm_since: Optional[float] = None
        last_click_at = -1e9
        last_action_at: Dict[str, float] = {}

        smooth_pt: Optional[Tuple[float, float]] = None
        prev_3f_x: Optional[float] = None
        prev_3f_t: float = 0.0
        prev_scroll_y: Optional[float] = None

        total_frames = 0
        hands_frames = 0
        face_touch_frames = 0
        pose_47_frames = 0
        bone_coverages: List[float] = []
        pinch_min_ratio: Optional[float] = None
        wrist_min_y: Optional[float] = None
        lumas: List[float] = []

        for idx, fr in enumerate(clip.frames):
            if not isinstance(fr, dict):
                continue
            total_frames += 1
            rel_t = float(_safe_float(fr.get("t"), idx * (1.0 / 30.0)) or 0.0)
            dt = max(1e-3, 1.0 / 30.0) if idx == 0 else max(1e-3, rel_t - float(_safe_float(clip.frames[idx - 1].get("t"), (idx - 1) / 30.0) or 0.0))
            hands, face, bones = _extract_frame_hands_face(fr)
            metrics = fr.get("metrics") if isinstance(fr.get("metrics"), dict) else {}
            luma_v = _safe_float(metrics.get("luma", fr.get("luma")))
            if luma_v is not None:
                lumas.append(luma_v)
            if bones:
                pose_47_frames += 1
                bone_coverages.append(
                    len(_VRM_POSE_47_SET.intersection(bones.keys())) / float(len(VRM_POSE_47_BONES))
                )

            if not hands:
                pose = "none"
                pose_counts[pose] = pose_counts.get(pose, 0) + 1
                pinch_confirm_since = None
                prev_3f_x = None
                prev_scroll_y = None
                continue

            hands_frames += 1
            lm = hands[0]["lm"]
            pw = _palm_width(lm)
            wrist_y = float(lm[WRIST][1])
            if wrist_min_y is None or wrist_y < wrist_min_y:
                wrist_min_y = wrist_y

            # 1) Face-touch safety guard
            if face_touch_guard and face and _hand_overlaps_face(
                lm, face, pad=face_touch_pad, depth_ratio=face_touch_depth
            ):
                face_touch_frames += 1
                pose = "face_touch"
                pose_counts[pose] = pose_counts.get(pose, 0) + 1
                pinch_active = False
                pinch_confirm_since = None
                prev_3f_x = None
                prev_scroll_y = None
                continue

            # 2) Session raise / resting zone gate
            if use_gate:
                if wrist_y > rest_zone_y:
                    session_active = False
                    pose = "resting"
                    pose_counts[pose] = pose_counts.get(pose, 0) + 1
                    pinch_active = False
                    pinch_confirm_since = None
                    continue
                if not session_active:
                    if wrist_y <= start_raise_y:
                        session_active = True
                        pose = "session_started"
                        pose_counts[pose] = pose_counts.get(pose, 0) + 1
                        continue
                    pose = "standby"
                    pose_counts[pose] = pose_counts.get(pose, 0) + 1
                    continue

            # 3) 21-point finger geometry & gesture classification
            idx_ext = _finger_extended(lm, INDEX_TIP, INDEX_PIP, INDEX_MCP)
            mid_ext = _finger_extended(lm, MIDDLE_TIP, MIDDLE_PIP, MIDDLE_MCP)
            rng_ext = _finger_extended(lm, RING_TIP, RING_PIP, RING_MCP)
            pnk_ext = _finger_extended(lm, PINKY_TIP, PINKY_PIP, PINKY_MCP)

            r_thumb_idx = _dist2d(lm[THUMB_TIP], lm[INDEX_TIP]) / pw
            r_thumb_mid = _dist2d(lm[THUMB_TIP], lm[MIDDLE_TIP]) / pw
            if pinch_min_ratio is None or r_thumb_idx < pinch_min_ratio:
                pinch_min_ratio = r_thumb_idx

            emitted: List[str] = []
            pose = "idle"

            # Pinch / Right-click state machine with hysteresis + pose_confirm_s
            if not pinch_active and r_thumb_idx <= pinch_down:
                if pinch_confirm_since is None:
                    pinch_confirm_since = rel_t
                if (rel_t - pinch_confirm_since) >= pose_confirm_s:
                    pinch_active = True
                    pinch_started_at = rel_t
                    pinch_drag_emitted = False
                    pinch_is_rclick = r_thumb_mid <= pinch_2f
                    pose = "rclick" if pinch_is_rclick else "pinch"
                else:
                    pose = "point"
            elif pinch_active:
                if r_thumb_idx >= pinch_up:
                    hold_s = rel_t - pinch_started_at
                    if pinch_drag_emitted:
                        emitted.append("pointer.up")
                    elif hold_s <= tap_max_s:
                        act = "pointer.rclick" if pinch_is_rclick else "pointer.click"
                        if (rel_t - last_action_at.get(act, -1e9)) >= refractory_s:
                            emitted.append(act)
                            last_action_at[act] = rel_t
                            last_click_at = rel_t
                    pose = "rclick" if pinch_is_rclick else "pinch"
                    pinch_active = False
                    pinch_is_rclick = False
                    pinch_drag_emitted = False
                    pinch_confirm_since = None
                else:
                    hold_s = rel_t - pinch_started_at
                    if not pinch_is_rclick and hold_s > tap_max_s and not pinch_drag_emitted:
                        emitted.append("pointer.down")
                        pinch_drag_emitted = True
                    pose = "rclick" if pinch_is_rclick else ("pinch_drag" if pinch_drag_emitted else "pinch")
            else:
                pinch_confirm_since = None
                # 3-finger workspace flick
                if idx_ext and mid_ext and rng_ext and not pnk_ext:
                    pose = "three_finger"
                    cx = float(lm[MIDDLE_TIP][0])
                    if prev_3f_x is not None and (rel_t - prev_3f_t) > 1e-3:
                        vx_pw = (cx - prev_3f_x) / (pw * max(1e-3, rel_t - prev_3f_t))
                        if abs(vx_pw) >= three_f_speed:
                            act = "workspace.next" if vx_pw > 0.0 else "workspace.prev"
                            if (rel_t - last_action_at.get(act, -1e9)) >= refractory_s:
                                emitted.append(act)
                                last_action_at[act] = rel_t
                                pose = "three_finger_flick"
                    prev_3f_x = cx
                    prev_3f_t = rel_t
                    prev_scroll_y = None
                # 2-finger scroll
                elif idx_ext and mid_ext and not rng_ext and not pnk_ext:
                    pose = "peace_scroll"
                    prev_3f_x = None
                    cy = 0.5 * (float(lm[INDEX_TIP][1]) + float(lm[MIDDLE_TIP][1]))
                    if prev_scroll_y is not None and (rel_t - last_click_at) >= scroll_after_click_s:
                        if abs(cy - prev_scroll_y) >= 0.008:
                            emitted.append("pointer.scroll")
                    prev_scroll_y = cy
                # 1-finger point & One-Euro-style smoothed cursor projection
                elif idx_ext and not mid_ext and not rng_ext and not pnk_ext:
                    pose = "point"
                    prev_3f_x = None
                    prev_scroll_y = None
                    raw_nx = (float(lm[INDEX_TIP][0]) - x_margin) / max(0.10, 1.0 - 2.0 * x_margin)
                    raw_ny = (float(lm[INDEX_TIP][1]) - y_top) / max(0.10, y_max - y_top)
                    raw_nx = max(0.0, min(1.0, raw_nx))
                    raw_ny = max(0.0, min(1.0, raw_ny))
                    if smooth_pt is None:
                        smooth_pt = (raw_nx, raw_ny)
                    else:
                        step = math.hypot(raw_nx - smooth_pt[0], raw_ny - smooth_pt[1])
                        speed = step / dt
                        eff_dz = settle_dz if speed < 0.35 else ptr_dz
                        if step >= eff_dz:
                            cutoff = min_cutoff + beta * speed
                            tau = 1.0 / (2.0 * math.pi * max(0.1, cutoff))
                            alpha = max(0.05, min(1.0, dt / (dt + tau)))
                            smooth_pt = (
                                smooth_pt[0] + alpha * (raw_nx - smooth_pt[0]),
                                smooth_pt[1] + alpha * (raw_ny - smooth_pt[1]),
                            )
                    ptr_pts.append((rel_t, smooth_pt[0], smooth_pt[1], pose))
                    emitted.append("pointer.move")
                else:
                    prev_3f_x = None
                    prev_scroll_y = None
                    pose = "palm" if (idx_ext and mid_ext and rng_ext and pnk_ext) else "standby"

            pose_counts[pose] = pose_counts.get(pose, 0) + 1
            for act in emitted:
                action_counts[act] = action_counts.get(act, 0) + 1
                if act not in ("pointer.move", "pointer.rel", "pointer.scroll"):
                    event_trace.append({"t": round(rel_t, 3), "state": pose, "action": act})

        exp_actions = list(clip.expected_actions)
        exp_states = list(clip.expected_states)
        forb_actions = list(clip.forbidden_actions)

        if not exp_actions:
            actions_ok = True
        elif clip.any_expected_action:
            actions_ok = any(action_counts.get(a, 0) > 0 for a in exp_actions)
        else:
            actions_ok = all(action_counts.get(a, 0) > 0 for a in exp_actions)

        states_ok = (not exp_states) or any(pose_counts.get(s, 0) > 0 for s in exp_states)
        forbidden_fired = [a for a in forb_actions if action_counts.get(a, 0) > 0]
        exp_set = set(exp_actions)
        bleed_actions = sum(
            int(v) for k, v in action_counts.items() if k not in exp_set and k != "pointer.move"
        )
        hands_ratio = round(hands_frames / max(1, total_frames), 3)
        low_visibility = bool(exp_actions and hands_ratio < 0.30)
        passed = bool(actions_ok and states_ok and not forbidden_fired)
        pstats = compute_pointer_jitter(ptr_pts)

        features: Dict[str, Any] = {
            "hands_frames": hands_frames,
            "face_touch_frames": face_touch_frames,
            "pose_47_frames": pose_47_frames,
            "bone_coverage": round(sum(bone_coverages) / len(bone_coverages), 3) if bone_coverages else 0.0,
            "pinch_min_ratio": round(pinch_min_ratio, 4) if pinch_min_ratio is not None else None,
            "wrist_min_y": round(wrist_min_y, 4) if wrist_min_y is not None else None,
            "avg_luma": round(sum(lumas) / len(lumas), 1) if lumas else None,
        }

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
            signal_ratio=hands_ratio,
            low_visibility=low_visibility,
            state_counts=pose_counts,
            action_counts=action_counts,
            jitter_rms=float(pstats["jitter_rms"]),
            reversals=int(pstats["reversals"]),
            edge_clamps=int(pstats["edge_clamps"]),
            event_trace=event_trace[:40],
            features=features,
            extra={"use_session_gate": use_gate},
        )

    def compute_kpis(
        self,
        frames: Sequence[FrameRecord],
        pointer_points: Sequence[Tuple[float, float, float, str]],
        undo_events: Sequence[Tuple[float, str, str]],
        *,
        window_s: float = 15.0,
    ) -> Dict[str, Any]:
        """Extract `awxr`-specific passive KPIs and anomaly codes."""
        del window_s
        n = len(frames)
        if n == 0:
            return {
                "hands_frames": 0,
                "face_touch_rate": 0.0,
                "unknown_pose_rate": 0.0,
                "stuck_standby_with_hand_rate": 0.0,
                "low_light_frame_rate": 0.0,
                "low_light_hand_drop_rate": 0.0,
                "cursor_jitter_rms": 0.0,
                "cursor_reversals_per_s": 0.0,
                "undo_after_gesture_count": 0,
                "pose_47_coverage": 0.0,
                "avg_luma": None,
                "avg_face_distance_m": None,
                "avg_palm_width": None,
                "anomalies": [],
            }

        hands_n = sum(1 for f in frames if f.signals.get("hands"))
        ft_n = sum(1 for f in frames if f.flags.get("face_touch") or f.state == "face_touch")
        unk_n = sum(1 for f in frames if f.state == "unknown")
        stuck_n = sum(
            1
            for f in frames
            if f.flags.get("stuck_standby")
            or (bool(f.signals.get("hands")) and f.state in ("standby", "resting"))
        )
        low_luma = [f for f in frames if f.metrics.get("luma") is not None and float(f.metrics["luma"]) < 25.0]
        low_luma_drop = sum(1 for f in low_luma if not f.signals.get("hands"))

        lumas = [float(f.metrics["luma"]) for f in frames if "luma" in f.metrics]
        fdists = [float(f.metrics["face_distance_m"]) for f in frames if "face_distance_m" in f.metrics]
        pws = [float(f.metrics["palm_width"]) for f in frames if "palm_width" in f.metrics]
        covs = [float(f.metrics["pose_47_coverage"]) for f in frames if "pose_47_coverage" in f.metrics]

        pstats = compute_pointer_jitter(pointer_points)
        jitter_rms = float(pstats["jitter_rms"])
        rev_per_s = float(pstats["reversals_per_s"])

        ft_rate = round(ft_n / n, 3)
        unk_rate = round(unk_n / max(1, hands_n), 3) if hands_n else 0.0
        stuck_rate = round(stuck_n / max(1, hands_n), 3) if hands_n else 0.0
        ll_rate = round(len(low_luma) / n, 3)
        ll_drop = round(low_luma_drop / len(low_luma), 3) if low_luma else 0.0
        undo_count = len(undo_events)

        anomalies: List[str] = []
        if jitter_rms >= 0.012 or rev_per_s >= 7.0:
            anomalies.append("high_cursor_jitter")
        if hands_n >= 10 and stuck_rate >= 0.60:
            anomalies.append("stuck_standby_with_hand")
        if hands_n >= 10 and unk_rate >= 0.45:
            anomalies.append("high_unknown_pose_rate")
        if n >= 20 and ft_rate >= 0.45:
            anomalies.append("frequent_face_touch_pause")
        if len(low_luma) >= 15 and ll_drop >= 0.75:
            anomalies.append("low_light_hand_drop")
        if undo_count >= 3:
            anomalies.append("high_undo_after_gesture")

        return {
            "hands_frames": hands_n,
            "face_touch_rate": ft_rate,
            "unknown_pose_rate": unk_rate,
            "stuck_standby_with_hand_rate": stuck_rate,
            "low_light_frame_rate": ll_rate,
            "low_light_hand_drop_rate": ll_drop,
            "cursor_jitter_rms": jitter_rms,
            "cursor_reversals_per_s": rev_per_s,
            "undo_after_gesture_count": undo_count,
            "pose_47_coverage": round(sum(covs) / len(covs), 3) if covs else 0.0,
            "avg_luma": round(sum(lumas) / len(lumas), 1) if lumas else None,
            "avg_face_distance_m": round(sum(fdists) / len(fdists), 3) if fdists else None,
            "avg_palm_width": round(sum(pws) / len(pws), 4) if pws else None,
            "anomalies": anomalies,
        }

    def diagnose_finding(
        self,
        clip: IncidentClip,
        eval_result: ClipEvalResult,
        config: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """Generate `awxr`-specific root-cause findings & bounded candidate patches."""
        findings: List[Dict[str, Any]] = []
        if not eval_result.passed and eval_result.forbidden_fired:
            if clip.label == "face_touch" or clip.incident_kind == "face_touch":
                cur_pad = float(config.get("face_touch_pad", 0.16))
                cur_depth = float(config.get("face_touch_depth_ratio", 0.68))
                findings.append(
                    {
                        "category": "face_touch_leak",
                        "severity": "high",
                        "clip_id": clip.id,
                        "label": clip.label,
                        "summary": (
                            f"Face-touch clip '{clip.id}' leaked {eval_result.forbidden_fired}; "
                            "expand face_touch_pad and tighten face_touch_depth_ratio."
                        ),
                        "evidence": {"forbidden_fired": eval_result.forbidden_fired},
                        "candidate_bundles": [
                            {
                                "name": "tighten_face_touch_guard",
                                "overrides": {
                                    "face_touch_pad": round(min(0.30, cur_pad + 0.06), 4),
                                    "face_touch_depth_ratio": round(max(0.48, cur_depth - 0.10), 4),
                                },
                            }
                        ],
                    }
                )
            elif clip.label in ("idle_typing", "incident_false_positive"):
                cur_raise = float(config.get("start_raise_y", 0.84))
                cur_pinch = float(config.get("pinch_down_ratio", 0.32))
                findings.append(
                    {
                        "category": "false_positive_gesture_leak",
                        "severity": "high",
                        "clip_id": clip.id,
                        "label": clip.label,
                        "summary": (
                            f"Negative clip '{clip.id}' fired {eval_result.forbidden_fired}; "
                            "raise activation height (lower start_raise_y) and tighten pinch_down_ratio."
                        ),
                        "evidence": {
                            "forbidden_fired": eval_result.forbidden_fired,
                            "wrist_min_y": eval_result.features.get("wrist_min_y"),
                            "pinch_min_ratio": eval_result.features.get("pinch_min_ratio"),
                        },
                        "candidate_bundles": [
                            {
                                "name": "raise_session_gate_and_pinch_guard",
                                "overrides": {
                                    "start_raise_y": round(max(0.70, cur_raise - 0.08), 4),
                                    "pinch_down_ratio": round(max(0.22, cur_pinch - 0.05), 4),
                                },
                            }
                        ],
                    }
                )
            else:
                cur_pinch = float(config.get("pinch_down_ratio", 0.32))
                cur_ref = float(config.get("gesture_refractory_s", 0.28))
                findings.append(
                    {
                        "category": "forbidden_action_leak",
                        "severity": "high",
                        "clip_id": clip.id,
                        "label": clip.label,
                        "summary": f"Clip '{clip.id}' fired forbidden actions {eval_result.forbidden_fired}.",
                        "evidence": {"forbidden_fired": eval_result.forbidden_fired},
                        "candidate_bundles": [
                            {
                                "name": "tighten_pinch_and_refractory",
                                "overrides": {
                                    "pinch_down_ratio": round(max(0.22, cur_pinch - 0.05), 4),
                                    "gesture_refractory_s": round(min(0.60, cur_ref + 0.10), 4),
                                },
                            }
                        ],
                    }
                )
        elif not eval_result.passed and not eval_result.actions_ok and not eval_result.low_visibility:
            if any(a in ("pointer.click", "pointer.dblclick") for a in eval_result.expected_actions):
                cur_down = float(config.get("pinch_down_ratio", 0.32))
                cur_up = float(config.get("pinch_up_ratio", 0.48))
                findings.append(
                    {
                        "category": "missed_pinch_click",
                        "severity": "medium",
                        "clip_id": clip.id,
                        "label": clip.label,
                        "summary": (
                            f"Missed pinch click on '{clip.id}' (pinch_min_ratio="
                            f"{eval_result.features.get('pinch_min_ratio')}); relax pinch_down_ratio."
                        ),
                        "evidence": {"pinch_min_ratio": eval_result.features.get("pinch_min_ratio")},
                        "candidate_bundles": [
                            {
                                "name": "relax_pinch_threshold",
                                "overrides": {
                                    "pinch_down_ratio": round(min(0.44, cur_down + 0.08), 4),
                                    "pinch_up_ratio": round(min(0.68, max(cur_up, cur_down + 0.18)), 4),
                                },
                            }
                        ],
                    }
                )
        if eval_result.jitter_rms >= 0.012:
            cur_cut = float(config.get("aim_smoothing_min_cutoff", 1.10))
            cur_dz = float(config.get("aim_settle_deadzone", 0.006))
            findings.append(
                {
                    "category": "high_cursor_jitter",
                    "severity": "medium",
                    "clip_id": clip.id,
                    "label": clip.label,
                    "summary": (
                        f"Cursor jitter_rms={eval_result.jitter_rms} on '{clip.id}'; "
                        "dampen aim_smoothing_min_cutoff and widen aim_settle_deadzone."
                    ),
                    "evidence": {"jitter_rms": eval_result.jitter_rms, "reversals": eval_result.reversals},
                    "candidate_bundles": [
                        {
                            "name": "damp_cursor_jitter",
                            "overrides": {
                                "aim_smoothing_min_cutoff": round(max(0.35, cur_cut * 0.55), 4),
                                "aim_settle_deadzone": round(min(0.025, cur_dz + 0.006), 5),
                            },
                        }
                    ],
                }
            )
        return findings
