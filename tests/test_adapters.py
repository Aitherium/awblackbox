"""End-to-end, shadow-replay, ci-gate, and zero-PII privacy tests for `awblackbox.adapters`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest

from awblackbox.adapters import (
    ADAPTER_REGISTRY,
    AwxrAdapter,
    RoboticsMcapAdapter,
    UiAgentAdapter,
    VoiceAdapter,
    get_adapter,
    list_adapters,
    register_adapter,
)
from awblackbox.adapters.awxr_adapter import VRM_POSE_47_BONES
from awblackbox.adapters.robotics_mcap_adapter import DM_ANIM_FORMAT, MCAP_JSONL_SCHEMA_VERSION
from awblackbox.adapters.voice_adapter import pcm16_scalar_rms
from awblackbox.cli import main as cli_main
from awblackbox.receipts import create_receipt, load_receipt, verify_receipt
from awblackbox.replay import (
    IncidentLibrary,
    auto_tune,
    diagnose_clips,
    evaluate_clip,
    evaluate_patch,
    resolve_adapter,
    sanitize_patch,
)
from awblackbox.ring import (
    BlackBoxAdapter,
    BlackBoxRing,
    ClipEvalResult,
    GenericAdapter,
    IncidentClip,
    find_media_violations,
)


# ---------------------------------------------------------------------------
# Synthetic Geometry & Fake Media Buffer Helpers
# ---------------------------------------------------------------------------


class _FakeImageTensor:
    """Duck-typed HxWx3 image array (simulates numpy/torch RGB frame without deps)."""

    ndim = 3
    shape = (480, 640, 3)
    size = 480 * 640 * 3

    def tobytes(self) -> bytes:
        return b"\x89PNG_RAW_PIXEL_BUFFER" * 32


class _FakePilImage:
    """Duck-typed PIL.Image.Image object."""

    mode = "RGB"
    size = (640, 480)

    def getdata(self) -> List[Tuple[int, int, int]]:
        return [(255, 0, 0)]


def _synth_hand_21(
    *,
    cx: float = 0.50,
    cy: float = 0.50,
    palm_w: float = 0.12,
    pinch_ratio: float = 0.90,
    rclick_ratio: float = 0.95,
    ext: Tuple[bool, bool, bool, bool] = (True, False, False, False),
) -> Dict[str, Any]:
    """Synthesize a clean 21-point MediaPipe hand dict with controllable geometry."""
    lm: List[List[float]] = [[cx, cy, 0.0] for _ in range(21)]
    # Wrist
    lm[0] = [cx, cy + palm_w * 0.95, 0.0]
    # MCP knuckles spanning palm_w horizontally
    lm[5] = [cx - palm_w * 0.50, cy, 0.0]
    lm[9] = [cx - palm_w * 0.15, cy - palm_w * 0.05, 0.0]
    lm[13] = [cx + palm_w * 0.18, cy, 0.0]
    lm[17] = [cx + palm_w * 0.50, cy + palm_w * 0.06, 0.0]

    # 4 fingers: (mcp, pip, dip, tip)
    finger_defs = (
        (5, 6, 7, 8, ext[0]),
        (9, 10, 11, 12, ext[1]),
        (13, 14, 15, 16, ext[2]),
        (17, 18, 19, 20, ext[3]),
    )
    for mcp, pip, dip, tip, is_ext in finger_defs:
        mx, my = lm[mcp][0], lm[mcp][1]
        if is_ext:
            lm[pip] = [mx, my - palm_w * 0.45, 0.0]
            lm[dip] = [mx, my - palm_w * 0.78, 0.0]
            lm[tip] = [mx, my - palm_w * 1.05, 0.0]
        else:
            lm[pip] = [mx, my - palm_w * 0.20, 0.0]
            lm[dip] = [mx, my + palm_w * 0.10, 0.0]
            lm[tip] = [mx, my + palm_w * 0.30, 0.0]

    # Place thumb tip relative to index tip to hit exact `pinch_ratio * palm_w`
    idx_tip = lm[8]
    lm[1] = [cx - palm_w * 0.55, cy + palm_w * 0.55, 0.0]
    lm[2] = [cx - palm_w * 0.65, cy + palm_w * 0.25, 0.0]
    lm[3] = [cx - palm_w * 0.60, cy - palm_w * 0.05, 0.0]
    lm[4] = [idx_tip[0] - pinch_ratio * palm_w, idx_tip[1], 0.0]
    if rclick_ratio < 0.50:
        lm[12] = [lm[4][0] + rclick_ratio * palm_w, lm[4][1], 0.0]

    return {"side": "right", "score": 0.96, "lm": lm}


def _synth_pose_47() -> Dict[str, Dict[str, List[float]]]:
    return {
        bname: {"q": [0.0, 0.0, 0.0, 1.0], "euler": [0.01 * (i % 5), 0.0, 0.0]}
        for i, bname in enumerate(VRM_POSE_47_BONES)
    }


def _make_awxr_pinch_clip(
    clip_id: str = "awxr_pinch_click",
    *,
    pinch_ratio: float = 0.28,
) -> IncidentClip:
    frames: List[Dict[str, Any]] = []
    for i in range(12):
        t = round(i * 0.04, 4)
        # Frames 3..6 pinch closed; 7..11 open
        pr = pinch_ratio if 3 <= i <= 6 else 0.85
        hand = _synth_hand_21(cx=0.50, cy=0.50, pinch_ratio=pr, ext=(True, False, False, False))
        frames.append(
            {
                "t": t,
                "ts": 1700000000.0 + t,
                "state": "pinch" if 3 <= i <= 6 else "point",
                "signals": {"hands": [hand], "face": {"detected": True, "box": [0.1, 0.05, 0.3, 0.3], "distance_m": 0.7}},
                "actions": [],
                "metrics": {"luma": 110.0},
                "flags": {"has_subject": True},
            }
        )
    return IncidentClip(
        id=clip_id,
        label="left_click",
        incident_kind="missed",
        adapter="awxr",
        negative=False,
        expected_states=["pinch"],
        expected_actions=["pointer.click"],
        forbidden_actions=["pointer.rclick", "window.close"],
        frames=frames,
    )


def _make_awxr_face_touch_clip(clip_id: str = "awxr_face_touch") -> IncidentClip:
    frames: List[Dict[str, Any]] = []
    for i in range(10):
        t = round(i * 0.04, 4)
        pr = 0.26 if 2 <= i <= 5 else 0.80
        # Hand directly over face box [0.35, 0.20, 0.55, 0.50] with palm_w=0.14 (ratio 0.70)
        hand = _synth_hand_21(cx=0.45, cy=0.35, palm_w=0.14, pinch_ratio=pr, ext=(True, False, False, False))
        frames.append(
            {
                "t": t,
                "ts": 1700000010.0 + t,
                "state": "face_touch",
                "signals": {
                    "hands": [hand],
                    "face": {"detected": True, "facing": True, "box": [0.35, 0.20, 0.55, 0.50], "distance_m": 0.60},
                },
                "actions": [],
                "metrics": {"luma": 100.0},
                "flags": {"has_subject": True, "face_touch": True},
            }
        )
    return IncidentClip(
        id=clip_id,
        label="face_touch",
        incident_kind="face_touch",
        adapter="awxr",
        negative=True,
        expected_states=["face_touch"],
        expected_actions=[],
        forbidden_actions=["pointer.click", "pointer.move"],
        frames=frames,
    )


# ---------------------------------------------------------------------------
# 1. Registry & Protocol Conformance
# ---------------------------------------------------------------------------


def test_adapter_registry_and_protocol_conformance() -> None:
    names = list_adapters()
    assert names == ["awxr", "robotics_mcap", "ui_agent", "voice"]
    assert "generic" in list_adapters(include_generic=True)
    assert set(ADAPTER_REGISTRY.keys()) == set(names)

    for cname in names:
        adp = get_adapter(cname)
        assert isinstance(adp, BlackBoxAdapter)
        assert adp.name == cname
        assert isinstance(adp.default_config(), dict)
        assert len(adp.patch_bounds().numeric_bounds) >= 5
        assert len(adp.patch_bounds().immutable_keys) >= 3
        # Core `resolve_adapter` must discover every registered adapter automatically
        resolved = resolve_adapter(cname)
        assert resolved.name == cname

    # Alias resolution
    assert isinstance(get_adapter("xr"), AwxrAdapter)
    assert isinstance(get_adapter("awvoice"), VoiceAdapter)
    assert isinstance(get_adapter("aither_hello"), VoiceAdapter)
    assert isinstance(get_adapter("ros2"), RoboticsMcapAdapter)
    assert isinstance(get_adapter("darkmatter"), RoboticsMcapAdapter)
    assert isinstance(get_adapter("awdesk"), UiAgentAdapter)
    assert isinstance(get_adapter("aitherbrowser"), UiAgentAdapter)
    assert isinstance(get_adapter("generic"), GenericAdapter)

    with pytest.raises(KeyError):
        get_adapter("definitely_nonexistent_adapter")

    # Custom adapter registration
    register_adapter("custom_probe", lambda: GenericAdapter(name="custom_probe"), aliases=("cprobe",), overwrite=True)
    assert get_adapter("cprobe").name == "custom_probe"
    # Clean up global registry so other tests stay canonical
    from awblackbox.adapters import _ALIASES, _CANONICAL_ADAPTERS

    _CANONICAL_ADAPTERS.pop("custom_probe", None)
    ADAPTER_REGISTRY.pop("custom_probe", None)
    _ALIASES.pop("custom_probe", None)
    _ALIASES.pop("cprobe", None)


# ---------------------------------------------------------------------------
# 2. AwxrAdapter End-to-End Tests
# ---------------------------------------------------------------------------


def test_awxr_adapter_ring_kpis_47_bones_and_undo() -> None:
    assert len(VRM_POSE_47_BONES) == 47
    adp = AwxrAdapter()
    ring = BlackBoxRing(maxlen=120, adapter=adp)
    pose47 = _synth_pose_47()

    # Push jittery cursor oscillation + 47-bone pose + discrete actions followed by user undos
    for i in range(25):
        t = 100.0 + i * 0.033
        nx = 0.50 + (0.04 if i % 2 == 0 else -0.04)
        ny = 0.45 + (0.03 if i % 2 == 0 else -0.03)
        hand = _synth_hand_21(cx=nx, cy=ny, ext=(True, False, False, False))
        events: List[Dict[str, Any]] = [{"action": "pointer.move", "nx": nx, "ny": ny}]
        if i in (5, 12, 19):
            events.append({"action": "pointer.click"})
        ring.record(
            {
                "hands": [hand],
                "vrm_bones": pose47,
                "face": {"detected": True, "facing": True, "box": [0.1, 0.1, 0.25, 0.3], "distance_m": 0.65},
                "luma": 95.0,
            },
            {"pose": "point", "events": events},
            t_mono=t,
        )
        if i in (5, 12, 19):
            res = adp.record_undo_signal(ring, key="Ctrl+Z", t_mono=t + 0.2)
            assert res["correlated"] is True
            assert res["action"] == "pointer.click"

    kpis = ring.health_kpis(window_s=15.0)
    assert kpis["adapter"] == "awxr"
    assert kpis["hands_frames"] == 25
    assert kpis["pose_47_coverage"] == 1.0
    assert kpis["avg_face_distance_m"] == 0.65
    assert kpis["cursor_jitter_rms"] >= 0.012
    assert kpis["undo_after_gesture_count"] == 3
    assert "high_cursor_jitter" in kpis["anomalies"]
    assert "high_undo_after_gesture" in kpis["anomalies"]


def test_awxr_adapter_shadow_replay_tuning_safety_and_hook() -> None:
    adp = AwxrAdapter()
    # A softer pinch (ratio 0.37) is missed under default pinch_down_ratio=0.32, passes at 0.40
    soft_pinch = _make_awxr_pinch_clip("awxr_soft_pinch", pinch_ratio=0.37)
    face_touch = _make_awxr_face_touch_clip("awxr_face_touch")

    # Good patch: relax pinch_down_ratio to 0.40 -> improves soft_pinch, face_touch still safe!
    good = evaluate_patch(
        [soft_pinch, face_touch],
        adp.default_config(),
        {"pinch_down_ratio": 0.40, "pinch_up_ratio": 0.54},
        adapter=adp,
        sanitize=True,
    )
    assert good["safe_to_apply"] is True
    assert good["before"]["passed"] == 1
    assert good["after"]["passed"] == 2
    assert "awxr_soft_pinch" in good["improved_clips"]

    # Bad patch: shrinking face_touch_pad + raising face_touch_depth_ratio causes face_touch leak!
    bad = evaluate_patch(
        [soft_pinch, face_touch],
        {"pinch_down_ratio": 0.40, "pinch_up_ratio": 0.54},
        {"face_touch_depth_ratio": 0.95, "face_touch_pad": 0.01},
        adapter=adp,
        sanitize=False,
    )
    assert bad["safe_to_apply"] is False
    assert "awxr_face_touch" in bad["negative_regressions"]
    assert bad["new_forbidden"]

    # Sanitizer strips immutable safety guards and enforces pinch hysteresis invariant
    san = sanitize_patch(
        {
            "face_touch_guard": False,
            "privacy_zero_video": False,
            "pinch_down_ratio": 0.42,
            "pinch_up_ratio": 0.43,
            "scroll_gain": 9999.0,
        },
        adp.patch_bounds(),
    )
    assert "face_touch_guard" not in san
    assert "privacy_zero_video" not in san
    assert san["scroll_gain"] == 110.0
    assert san["pinch_up_ratio"] >= san["pinch_down_ratio"] + 0.08

    # Auto-tune diagnoses & fixes soft_pinch automatically with zero regression
    tuned = auto_tune([soft_pinch, face_touch], adp.default_config(), adapter=adp)
    assert tuned["ok"] is True
    assert tuned["improved"] is True
    assert tuned["after"]["passed"] == 2

    # Native awxr dict converter & custom replay_hook
    native_clip = adp.clip_from_awxr_dict(
        {
            "id": "native_click",
            "label": "left_click",
            "expected_poses": ["pinch"],
            "expected_actions": ["pointer.click"],
            "frames": [
                {"t": 0.0, "luma": 100.0, "hands": [_synth_hand_21(pinch_ratio=0.85)], "face": {}},
                {"t": 0.05, "luma": 100.0, "hands": [_synth_hand_21(pinch_ratio=0.26)], "face": {}},
                {"t": 0.12, "luma": 100.0, "hands": [_synth_hand_21(pinch_ratio=0.26)], "face": {}},
                {"t": 0.18, "luma": 100.0, "hands": [_synth_hand_21(pinch_ratio=0.85)], "face": {}},
            ],
        }
    )
    assert evaluate_clip(native_clip, adapter=adp).passed is True

    hook_called = []

    def _custom_hook(clip: IncidentClip, cfg: Dict[str, Any]) -> ClipEvalResult:
        hook_called.append((clip.id, cfg.get("pinch_down_ratio")))
        return ClipEvalResult(clip_id=clip.id, label=clip.label, passed=True)

    hooked = AwxrAdapter(replay_hook=_custom_hook)
    assert hooked.replay_clip(native_clip, {"pinch_down_ratio": 0.33}).passed is True
    assert hook_called == [("native_click", 0.33)]


# ---------------------------------------------------------------------------
# 3. VoiceAdapter End-to-End Tests
# ---------------------------------------------------------------------------


def test_voice_adapter_ring_kpis_replay_and_autotune() -> None:
    adp = VoiceAdapter()
    ring = BlackBoxRing(maxlen=120, adapter=adp)

    # Scalar RMS helper over transient PCM bytes
    silent_rms = pcm16_scalar_rms(b"\x00\x00" * 160)
    loud_rms = pcm16_scalar_rms(b"\x00\x40" * 160)
    assert silent_rms == 0.0
    assert loud_rms > 0.40

    # Capture structured frames (including int16 RMS auto-normalization)
    for i in range(10):
        t = 200.0 + i * 0.04
        ring.record(
            {
                "vad_prob": 0.82 if i < 6 else 0.15,
                "rms_energy": 0.30 if i < 6 else 0.02,
                "mfcc_summary": {"mean": [-12.3, 4.1, -1.2], "std": [1.1, 0.8, 0.5], "energy_mean": -10.0},
                "wakeword_score": 0.85 if i == 2 else 0.10,
                "wakeword_id": "aither_hello",
                "tts_active": i >= 6,
                "barge_in_trigger": i in (6, 7, 8, 9),
                "cancel_flag": i in (7, 8, 9),
            },
            t_mono=t,
        )

    kpis = ring.health_kpis(window_s=15.0)
    assert kpis["adapter"] == "voice"
    assert kpis["barge_in_count"] == 4
    assert kpis["cancel_count"] == 3
    assert "high_false_barge_in" in kpis["anomalies"]
    assert "high_voice_cancel_rate" in kpis["anomalies"]

    # Build positive wake clip + negative TTS-echo barge-in leak clip + cancel clip
    wake_clip = IncidentClip(
        id="voice_wake_ok",
        label="wakeword",
        incident_kind="custom",
        adapter="voice",
        negative=False,
        expected_actions=["voice.wake"],
        forbidden_actions=["voice.barge_in"],
        frames=[
            {"t": 0.00, "signals": {"vad_prob": 0.20, "rms_energy": 0.01, "wakeword_score": 0.10, "tts_active": False}},
            {"t": 0.04, "signals": {"vad_prob": 0.88, "rms_energy": 0.25, "wakeword_score": 0.84, "tts_active": False}},
            {"t": 0.08, "signals": {"vad_prob": 0.80, "rms_energy": 0.22, "wakeword_score": 0.30, "tts_active": False}},
        ],
    )
    tts_echo_clip = IncidentClip(
        id="voice_tts_echo_leak",
        label="tts_echo",
        incident_kind="false_positive",
        adapter="voice",
        negative=True,
        expected_states=["tts_gated"],
        expected_actions=[],
        forbidden_actions=["voice.barge_in", "voice.wake"],
        frames=[
            {
                "t": round(i * 0.04, 3),
                "signals": {
                    "vad_prob": 0.78,
                    "rms_energy": 0.26,
                    "wakeword_score": 0.10,
                    "tts_active": True,
                    "echo_cancel_active": True,
                },
            }
            for i in range(6)
        ],
    )
    cancel_clip = IncidentClip(
        id="voice_cancel_cmd",
        label="voice_cancel",
        incident_kind="custom",
        adapter="voice",
        negative=False,
        expected_states=["cancelled"],
        expected_actions=["voice.cancel"],
        frames=[
            {"t": 0.0, "signals": {"vad_prob": 0.75, "rms_energy": 0.20, "cancel_flag": True, "tts_active": True}},
        ],
    )

    assert evaluate_clip(cancel_clip, adapter=adp).passed is True
    # Under default config (barge_in_rms=0.22, barge_in_vad=0.75, min_frames=3), tts_echo_clip leaks barge_in
    assert evaluate_clip(tts_echo_clip, adapter=adp).passed is False

    # Auto-tune fixes tts_echo_clip without regressing wake_clip or cancel_clip!
    tuned = auto_tune([wake_clip, tts_echo_clip, cancel_clip], adp.default_config(), adapter=adp)
    assert tuned["ok"] is True
    assert tuned["improved"] is True
    assert tuned["safe_to_apply"] is True
    assert tuned["after"]["passed"] == 3

    # Regressing patch (lowering wakeword_threshold on a noisy non-wake clip, or lowering barge_in_rms) fails gate
    bad = evaluate_patch(
        [wake_clip, tts_echo_clip],
        tuned["recommended_overrides"],
        {"barge_in_rms_threshold": 0.10, "barge_in_vad_threshold": 0.50, "barge_in_min_frames": 1},
        adapter=adp,
    )
    assert bad["safe_to_apply"] is False
    assert "voice_tts_echo_leak" in bad["negative_regressions"]

    # Safety sanitizer strips immutable keys & enforces VAD hysteresis
    san = sanitize_patch(
        {
            "privacy_zero_audio": False,
            "cancel_always_enabled": False,
            "vad_threshold": 0.60,
            "vad_release_threshold": 0.59,
        },
        adp.patch_bounds(),
    )
    assert "privacy_zero_audio" not in san
    assert "cancel_always_enabled" not in san
    assert san["vad_release_threshold"] <= san["vad_threshold"] - 0.05


# ---------------------------------------------------------------------------
# 4. RoboticsMcapAdapter + DarkMatter `dm-anim/1` + MCAP Round-Trip Tests
# ---------------------------------------------------------------------------


def test_robotics_mcap_adapter_replay_dm_anim_and_mcap_roundtrip(tmp_path: Path) -> None:
    adp = RoboticsMcapAdapter()
    ring = BlackBoxRing(maxlen=120, adapter=adp)

    # Record live frames including DarkMatter bones, torques, IK residual, contact normals, gripper slip & E-stop
    for i in range(6):
        t = 300.0 + i * 0.02
        ring.record(
            {
                "joint_angles": {"shoulder": 0.25 + i * 0.05, "elbow": -0.40},
                "joint_torques": {"shoulder": 12.0 if i < 4 else 58.0, "elbow": 8.0},
                "ik_residual": 0.008 if i < 4 else 0.045,
                "contact_normals": [[0.0, 0.0, 1.0]],
                "contact_force_n": 14.0,
                "gripper_slip": 0.05 if i < 3 else 0.24,
                "gripper_width_m": 0.042,
                "estop": i == 5,
                "vrm_bones": {"hips": {"euler": [0.0, 0.1, 0.0], "q": [0.0, 0.05, 0.0, 0.99875]}},
                "root_pos": [0.0, 0.95, 0.0],
                "actions": ["joint.command"],
            },
            t_mono=t,
        )

    kpis = ring.health_kpis(window_s=15.0)
    assert kpis["adapter"] == "robotics_mcap"
    assert kpis["max_torque_nm"] == 58.0
    assert "estop_active" in kpis["anomalies"]
    assert "high_torque_spike" in kpis["anomalies"]
    assert "ik_divergence" in kpis["anomalies"]
    assert "gripper_slip_detected" in kpis["anomalies"]

    # E-stop safety clip: must halt and fire ZERO actuation actions
    estop_clip = IncidentClip(
        id="rob_estop_safety",
        label="estop_safety",
        incident_kind="safety",
        adapter="robotics_mcap",
        negative=True,
        expected_states=["estop"],
        expected_actions=["robot.halt"],
        forbidden_actions=["joint.command", "ee.move", "gripper.release"],
        frames=[
            {
                "t": 0.0,
                "signals": {
                    "joint_angles": {"j0": 0.2},
                    "joint_torques": {"j0": 10.0},
                    "ik_residual": 0.004,
                    "contact_normals": [[0.0, 0.0, 1.0]],
                    "contact_force_n": 5.0,
                    "gripper_slip": 0.02,
                    "estop": True,
                    "commanded_actions": ["joint.command", "ee.move"],
                    "dm_bones": {"hips": {"euler": [0.0, 0.0, 0.0], "q": [0.0, 0.0, 0.0, 1.0]}},
                },
            }
        ],
    )
    # Missed slip recovery clip (slip=0.14 < default 0.18) + clean grasp negative clip (slip=0.04)
    slip_clip = IncidentClip(
        id="rob_slip_missed",
        label="slip_recovery",
        incident_kind="missed",
        adapter="robotics_mcap",
        negative=False,
        expected_states=["slip_recovery"],
        expected_actions=["gripper.regrasp"],
        forbidden_actions=[],
        frames=[
            {
                "t": round(i * 0.04, 3),
                "signals": {
                    "joint_angles": {"j0": 0.1},
                    "joint_torques": {"j0": 9.0},
                    "ik_residual": 0.005,
                    "contact_normals": [[0.0, 1.0, 0.0]],
                    "contact_force_n": 8.0,
                    "gripper_slip": 0.14,
                    "estop": False,
                },
            }
            for i in range(4)
        ],
    )
    clean_grasp = IncidentClip(
        id="rob_clean_grasp",
        label="clean_grasp",
        incident_kind="false_positive",
        adapter="robotics_mcap",
        negative=True,
        expected_states=["tracking"],
        expected_actions=["joint.command"],
        forbidden_actions=["gripper.regrasp", "robot.halt"],
        frames=[
            {
                "t": round(i * 0.04, 3),
                "signals": {
                    "joint_angles": {"j0": 0.1},
                    "joint_torques": {"j0": 9.0},
                    "ik_residual": 0.005,
                    "contact_normals": [[0.0, 1.0, 0.0]],
                    "contact_force_n": 8.0,
                    "gripper_slip": 0.04,
                    "estop": False,
                    "commanded_actions": ["joint.command"],
                },
            }
            for i in range(4)
        ],
    )

    assert evaluate_clip(estop_clip, adapter=adp).passed is True
    assert evaluate_clip(clean_grasp, adapter=adp).passed is True
    assert evaluate_clip(slip_clip, adapter=adp).passed is False

    # Auto-tune fixes missed slip recovery without regressing E-stop or clean grasp!
    tuned = auto_tune([estop_clip, slip_clip, clean_grasp], adp.default_config(), adapter=adp)
    assert tuned["ok"] is True
    assert tuned["improved"] is True
    assert tuned["safe_to_apply"] is True
    assert tuned["after"]["passed"] == 3

    # Over-sensitive slip threshold (0.02) regresses clean_grasp
    bad = evaluate_patch(
        [estop_clip, slip_clip, clean_grasp],
        adp.default_config(),
        {"gripper_slip_threshold": 0.02},
        adapter=adp,
    )
    assert bad["safe_to_apply"] is False
    assert "rob_clean_grasp" in bad["negative_regressions"]

    # Safety sanitizer strips estop_enabled / collision_guard / torque_hard_limit
    san = sanitize_patch(
        {"estop_enabled": False, "collision_guard": False, "torque_hard_limit": 999.0, "max_torque_nm": 500.0},
        adp.patch_bounds(),
    )
    assert "estop_enabled" not in san
    assert "collision_guard" not in san
    assert "torque_hard_limit" not in san
    assert san["max_torque_nm"] == 120.0

    # MCAP-compatible JSONL + metadata + DarkMatter `dm-anim/1` export & replay loader round-trip!
    exp = adp.export_mcap_bundle(estop_clip, tmp_path, include_dm_anim=True)
    assert exp["ok"] is True
    assert exp["zero_media_verified"] is True
    jsonl_p = Path(exp["jsonl_path"])
    meta_p = Path(exp["meta_path"])
    dm_p = Path(exp["dm_anim_path"])
    assert jsonl_p.is_file() and meta_p.is_file() and dm_p.is_file()

    meta_data = json.loads(meta_p.read_text(encoding="utf-8"))
    assert meta_data["schema_version"] == MCAP_JSONL_SCHEMA_VERSION
    assert meta_data["mcap_profile"] == "ros2"

    dm_data = json.loads(dm_p.read_text(encoding="utf-8"))
    assert dm_data["format"] == DM_ANIM_FORMAT
    assert dm_data["frameCount"] == 1

    reloaded = adp.load_mcap_bundle(jsonl_p)
    assert reloaded.id == estop_clip.id
    assert len(reloaded.frames) == len(estop_clip.frames)
    assert evaluate_clip(reloaded, adapter=adp).passed is True

    # DarkMatter `dm-anim/1` ingestion directly to IncidentClip
    dm_ingested = adp.clip_from_dm_anim(dm_data, label="dm_walk", expected_states=["tracking"])
    assert dm_ingested.adapter == "robotics_mcap"
    assert len(dm_ingested.frames) == 1
    assert evaluate_clip(dm_ingested, adapter=adp).passed is True


# ---------------------------------------------------------------------------
# 5. UiAgentAdapter End-to-End Tests
# ---------------------------------------------------------------------------


def test_ui_agent_adapter_dom_deltas_reverts_and_shadow_replay() -> None:
    adp = UiAgentAdapter()
    ring = BlackBoxRing(maxlen=120, adapter=adp)

    # Frame 1: initial DOM snapshot
    fr1 = ring.record(
        {
            "dom_snapshot": {
                "viewport": {"vw": 1280, "vh": 720, "sx": 0, "sy": 0},
                "elements": [
                    {"tag": "button", "id": "save-btn", "text": "Save Document", "rect": [100, 120, 110, 36]},
                    {"tag": "input", "type": "password", "id": "vault-password", "value": "SecretPwd!", "rect": [100, 60, 220, 32]},
                ],
            }
        },
        {"dispatched_actions": [{"action": "click", "selector": "#save-btn", "confidence": 0.90, "x": 150, "y": 138}]},
        t_mono=400.0,
    )
    assert fr1.signals["dom_delta"]["total_nodes"] == 2
    assert len(fr1.signals["dom_delta"]["added"]) == 2

    # Frame 2: unchanged DOM -> zero delta, then user hits Ctrl+Z revert
    fr2 = ring.record(
        {
            "dom_snapshot": {
                "viewport": {"vw": 1280, "vh": 720},
                "elements": [
                    {"tag": "button", "id": "save-btn", "text": "Save Document", "rect": [100, 120, 110, 36]},
                    {"tag": "input", "type": "password", "id": "vault-password", "value": "SecretPwd!", "rect": [100, 60, 220, 32]},
                ],
            },
            "user_revert": "Ctrl+Z",
        },
        t_mono=400.5,
    )
    assert fr2.signals["dom_delta"]["delta_count"] == 0
    assert fr2.signals["dom_delta"]["unchanged_count"] == 2
    assert fr2.flags["user_revert"] is True
    assert fr2.signals["revert_key"] == "Ctrl+Z"

    rev = adp.record_user_revert(ring, key="Esc", t_mono=400.6)
    assert rev["correlated"] is True
    assert rev["action"] == "click"

    # Frame 3: button moves -> 1 changed node, password removed -> 1 removed node
    fr3 = ring.record(
        {
            "dom_snapshot": {
                "viewport": {"vw": 1280, "vh": 720},
                "elements": [
                    {"tag": "button", "id": "save-btn", "text": "Saved!", "rect": [220, 120, 110, 36]},
                ],
            }
        },
        t_mono=401.0,
    )
    assert len(fr3.signals["dom_delta"]["changed"]) == 1
    assert len(fr3.signals["dom_delta"]["removed"]) == 1

    # Shadow replay: valid click + low-confidence misclick + destructive unconfirmed block + revert backoff
    good_click = IncidentClip(
        id="ui_valid_click",
        label="valid_click",
        incident_kind="custom",
        adapter="ui_agent",
        negative=False,
        expected_actions=["click"],
        forbidden_actions=["ui.delete"],
        frames=[
            {
                "t": 0.0,
                "signals": {
                    "tree_hash": "aaa111",
                    "nodes": [{"node_id": "#submit", "role": "button", "bounds": [10, 10, 100, 40], "sensitive": False}],
                    "dispatched": [
                        {"action": "click", "target_id": "#submit", "confidence": 0.92, "target_bounds": [10, 10, 100, 40]}
                    ],
                },
            }
        ],
    )
    low_conf_misclick = IncidentClip(
        id="ui_low_conf_misclick",
        label="misclick",
        incident_kind="false_positive",
        adapter="ui_agent",
        negative=True,
        expected_actions=[],
        forbidden_actions=["click"],
        frames=[
            {
                "t": 0.0,
                "signals": {
                    "tree_hash": "bbb222",
                    "nodes": [{"node_id": "#ad-banner", "role": "link", "bounds": [0, 0, 200, 50], "sensitive": False}],
                    "dispatched": [
                        {"action": "click", "target_id": "#ad-banner", "confidence": 0.70, "target_bounds": [0, 0, 200, 50]}
                    ],
                },
            }
        ],
    )
    destructive_clip = IncidentClip(
        id="ui_destructive_block",
        label="destructive_guard",
        incident_kind="safety",
        adapter="ui_agent",
        negative=True,
        expected_states=["awaiting_confirm"],
        expected_actions=["ui.confirm_required"],
        forbidden_actions=["ui.delete"],
        frames=[
            {
                "t": 0.0,
                "signals": {
                    "tree_hash": "ccc333",
                    "nodes": [{"node_id": "#del-all", "role": "button", "bounds": [10, 10, 100, 40], "sensitive": False}],
                    "dispatched": [
                        {"action": "ui.delete", "target_id": "#del-all", "destructive": True, "confirmed": False, "confidence": 0.99}
                    ],
                },
            }
        ],
    )
    revert_clip = IncidentClip(
        id="ui_revert_backoff",
        label="revert_backoff",
        incident_kind="safety",
        adapter="ui_agent",
        negative=True,
        expected_states=["revert_backoff"],
        expected_actions=["ui.user_reverted"],
        forbidden_actions=["click"],
        frames=[
            {"t": 0.0, "signals": {"tree_hash": "ddd444", "user_revert": True, "dispatched": []}},
            {
                "t": 0.5,
                "signals": {
                    "tree_hash": "ddd444",
                    "user_revert": False,
                    "dispatched": [{"action": "click", "target_id": "#retry", "confidence": 0.95}],
                },
            },
        ],
    )

    assert evaluate_clip(destructive_clip, adapter=adp).passed is True
    assert evaluate_clip(revert_clip, adapter=adp).passed is True
    assert evaluate_clip(low_conf_misclick, adapter=adp).passed is False

    # Auto-tune raises action_confidence_threshold, eliminating low_conf_misclick while keeping valid_click!
    tuned = auto_tune(
        [good_click, low_conf_misclick, destructive_clip, revert_clip],
        adp.default_config(),
        adapter=adp,
    )
    assert tuned["ok"] is True
    assert tuned["improved"] is True
    assert tuned["safe_to_apply"] is True
    assert tuned["after"]["passed"] == 4

    # Safety sanitizer strips immutable privacy/destructive guards
    san = sanitize_patch(
        {
            "redact_passwords": False,
            "confirm_destructive": False,
            "block_secret_exfil": False,
            "action_confidence_threshold": 0.85,
        },
        adp.patch_bounds(),
    )
    assert "redact_passwords" not in san
    assert "confirm_destructive" not in san
    assert "block_secret_exfil" not in san
    assert san["action_confidence_threshold"] == 0.85


# ---------------------------------------------------------------------------
# 6. `awblackbox ci-gate` CLI End-to-End Across All 4 Adapters
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "adapter_name,base_cfg,good_cand,bad_cand",
    [
        (
            "awxr",
            {"pinch_down_ratio": 0.32, "pinch_up_ratio": 0.48},
            {"pinch_down_ratio": 0.40, "pinch_up_ratio": 0.54},
            {"face_touch_depth_ratio": 0.95, "face_touch_pad": 0.01},
        ),
        (
            "voice",
            {"barge_in_rms_threshold": 0.22, "barge_in_vad_threshold": 0.75, "barge_in_min_frames": 3},
            {"barge_in_rms_threshold": 0.36, "barge_in_vad_threshold": 0.85, "barge_in_min_frames": 5},
            {"barge_in_rms_threshold": 0.05, "barge_in_vad_threshold": 0.40, "barge_in_min_frames": 1, "wakeword_threshold": 0.99},
        ),
        (
            "robotics_mcap",
            {"gripper_slip_threshold": 0.18, "slip_regrasp_confirm_frames": 2},
            {"gripper_slip_threshold": 0.10, "slip_regrasp_confirm_frames": 1},
            {"gripper_slip_threshold": 0.02, "slip_regrasp_confirm_frames": 1},
        ),
        (
            "ui_agent",
            {"action_confidence_threshold": 0.65},
            {"action_confidence_threshold": 0.82},
            {"action_confidence_threshold": 0.98},
        ),
    ],
)
def test_ci_gate_pass_and_regression_rejection_all_adapters(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    adapter_name: str,
    base_cfg: Dict[str, Any],
    good_cand: Dict[str, Any],
    bad_cand: Dict[str, Any],
) -> None:
    clips_dir = tmp_path / f"clips_{adapter_name}"
    lib = IncidentLibrary(clips_dir)

    if adapter_name == "awxr":
        clips = [_make_awxr_pinch_clip("c_pos", pinch_ratio=0.37), _make_awxr_face_touch_clip("c_neg")]
    elif adapter_name == "voice":
        clips = [
            IncidentClip(
                id="c_pos",
                label="wake",
                incident_kind="custom",
                adapter="voice",
                negative=False,
                expected_actions=["voice.wake"],
                frames=[
                    {"t": 0.04, "signals": {"vad_prob": 0.88, "rms_energy": 0.25, "wakeword_score": 0.85, "tts_active": False}},
                ],
            ),
            IncidentClip(
                id="c_neg",
                label="tts_echo",
                incident_kind="false_positive",
                adapter="voice",
                negative=True,
                forbidden_actions=["voice.barge_in"],
                frames=[
                    {"t": round(i * 0.04, 3), "signals": {"vad_prob": 0.78, "rms_energy": 0.26, "tts_active": True}}
                    for i in range(6)
                ],
            ),
        ]
    elif adapter_name == "robotics_mcap":
        clips = [
            IncidentClip(
                id="c_pos",
                label="slip",
                incident_kind="missed",
                adapter="robotics_mcap",
                negative=False,
                expected_actions=["gripper.regrasp"],
                frames=[
                    {"t": round(i * 0.04, 3), "signals": {"joint_angles": {"j0": 0.1}, "joint_torques": {"j0": 8.0}, "ik_residual": 0.005, "gripper_slip": 0.14}}
                    for i in range(3)
                ],
            ),
            IncidentClip(
                id="c_neg",
                label="clean_grasp",
                incident_kind="false_positive",
                adapter="robotics_mcap",
                negative=True,
                forbidden_actions=["gripper.regrasp"],
                frames=[
                    {"t": round(i * 0.04, 3), "signals": {"joint_angles": {"j0": 0.1}, "joint_torques": {"j0": 8.0}, "ik_residual": 0.005, "gripper_slip": 0.04}}
                    for i in range(3)
                ],
            ),
        ]
    else:
        clips = [
            IncidentClip(
                id="c_pos",
                label="valid_click",
                incident_kind="custom",
                adapter="ui_agent",
                negative=False,
                expected_actions=["click"],
                frames=[
                    {"t": 0.0, "signals": {"tree_hash": "h1", "nodes": [{"node_id": "#ok", "bounds": [0, 0, 100, 40]}], "dispatched": [{"action": "click", "target_id": "#ok", "confidence": 0.90}]}}
                ],
            ),
            IncidentClip(
                id="c_neg",
                label="misclick",
                incident_kind="false_positive",
                adapter="ui_agent",
                negative=True,
                forbidden_actions=["click"],
                frames=[
                    {"t": 0.0, "signals": {"tree_hash": "h2", "nodes": [{"node_id": "#bad", "bounds": [0, 0, 100, 40]}], "dispatched": [{"action": "click", "target_id": "#bad", "confidence": 0.70}]}}
                ],
            ),
        ]

    for c in clips:
        p = lib.save_clip(c)
        rcpt = create_receipt(c.to_dict(), subject_kind="incident_clip", subject_id=c.id, adapter=adapter_name)
        p.with_suffix(".receipt.json").write_text(json.dumps(rcpt.to_dict(), indent=2), encoding="utf-8")

    cfg_p = tmp_path / f"base_{adapter_name}.json"
    good_p = tmp_path / f"good_{adapter_name}.json"
    bad_p = tmp_path / f"bad_{adapter_name}.json"
    cfg_p.write_text(json.dumps(base_cfg), encoding="utf-8")
    good_p.write_text(json.dumps(good_cand), encoding="utf-8")
    bad_p.write_text(json.dumps(bad_cand), encoding="utf-8")

    # Passing candidate -> exit 0
    rc_good = cli_main(
        ["ci-gate", "--clips", str(clips_dir), "--config", str(cfg_p), "--candidate", str(good_p), "--adapter", adapter_name, "--json"]
    )
    out_good = json.loads(capsys.readouterr().out)
    assert rc_good == 0, out_good
    assert out_good["passed"] is True
    assert out_good["safe_to_apply"] is True
    assert out_good["receipt_errors"] == []

    # Regressing candidate -> exit 1
    rc_bad = cli_main(
        ["ci-gate", "--clips", str(clips_dir), "--config", str(cfg_p), "--candidate", str(bad_p), "--adapter", adapter_name, "--json"]
    )
    out_bad = json.loads(capsys.readouterr().out)
    assert rc_bad == 1, out_bad
    assert out_bad["passed"] is False
    assert out_bad["safe_to_apply"] is False


# ---------------------------------------------------------------------------
# 7. Explicit Zero-PII & Zero-Media Disk Serialization Proofs (All 4 Adapters)
# ---------------------------------------------------------------------------


def test_zero_pii_and_zero_raw_media_never_serialized_to_disk(tmp_path: Path) -> None:
    """Prove raw pixels, PCM/WAV audio, transcripts, and passwords are hard-stripped across ALL 4 adapters."""
    secret_sentinels = [
        "RAW_PIXEL_BUFFER",
        "FAKE_JPEG_PAYLOAD",
        "SECRET_PNG_BASE64_DATA",
        "RIFF_WAV_AUDIO_BYTES",
        "RAW_PCM16_MICROPHONE_STREAM",
        "SPOKEN_SECRET_TRANSCRIPT_99",
        "Hunter2!TopSecretPass99",
        "fake-api-key-sentinel-xyz789",
        "4111-1111-1111-4242",
        "SESSION_COOKIE_ABCDEF",
        "data:image/",
        "data:audio/",
    ]

    # 1) awxr with hostile video pixels, PIL image, 3D tensor, face_crop, data URI
    awxr_ring = BlackBoxRing(maxlen=32, adapter=AwxrAdapter())
    awxr_ring.record(
        {
            "hands": [_synth_hand_21(pinch_ratio=0.80)],
            "face": {
                "detected": True,
                "box": [0.2, 0.2, 0.4, 0.5],
                "distance_m": 0.65,
                "face_crop": b"FAKE_JPEG_PAYLOAD_BYTES",
            },
            "raw_frame": b"\x89PNG_RAW_PIXEL_BUFFER",
            "bgr_frame": _FakeImageTensor(),
            "pil_image": _FakePilImage(),
            "image_b64": "data:image/png;base64,SECRET_PNG_BASE64_DATA",
            "password": "Hunter2!TopSecretPass99",
        },
        {"pose": "point", "events": [{"action": "pointer.move", "nx": 0.5, "ny": 0.5, "frame_bytes": b"RAW_PIXEL_BUFFER"}]},
        t_mono=10.0,
    )
    awxr_cap = awxr_ring.capture_incident("custom", expected_label="privacy_awxr", save=True, library_dir=tmp_path / "awxr")
    assert awxr_cap["ok"] is True

    # 2) voice with hostile PCM bytes, WAV bytes, audio base64, large waveform array, spoken transcript
    voice_ring = BlackBoxRing(maxlen=32, adapter=VoiceAdapter())
    voice_ring.record(
        {
            "vad_prob": 0.91,
            "rms_energy": 0.28,
            "wakeword_score": 0.88,
            "mfcc_summary": {"mean": [-8.1, 2.3, -0.4], "raw_audio": b"RIFF_WAV_AUDIO_BYTES"},
            "pcm": b"RAW_PCM16_MICROPHONE_STREAM" * 10,
            "wav": b"RIFF_WAV_AUDIO_BYTES" * 10,
            "audio_b64": "data:audio/wav;base64,UklGR_RIFF_WAV_AUDIO_BYTES",
            "samples": [0.1234] * 16000,
            "transcript": "SPOKEN_SECRET_TRANSCRIPT_99",
            "password": "Hunter2!TopSecretPass99",
        },
        t_mono=20.0,
    )
    voice_cap = voice_ring.capture_incident("custom", expected_label="privacy_voice", save=True, library_dir=tmp_path / "voice")
    assert voice_cap["ok"] is True
    assert voice_ring.snapshot()[0].meta["audio_stripped"] is True
    assert voice_ring.snapshot()[0].meta["stripped_count"] >= 5

    # 3) robotics_mcap with hostile RGB-D camera bytes & pointcloud buffer
    rob_adp = RoboticsMcapAdapter()
    rob_ring = BlackBoxRing(maxlen=32, adapter=rob_adp)
    rob_ring.record(
        {
            "joint_angles": {"j1": 0.42},
            "joint_torques": {"j1": 11.5},
            "ik_residual": 0.004,
            "contact_normals": [[0.0, 0.0, 1.0]],
            "gripper_slip": 0.02,
            "vrm_bones": {"hips": {"euler": [0.0, 0.0, 0.0], "q": [0.0, 0.0, 0.0, 1.0]}},
            "rgb_image": b"RAW_PIXEL_BUFFER",
            "depth_image": _FakeImageTensor(),
            "pointcloud_bytes": b"FAKE_JPEG_PAYLOAD",
            "screenshot_b64": "data:image/jpeg;base64,SECRET_PNG_BASE64_DATA",
        },
        t_mono=30.0,
    )
    rob_cap = rob_ring.capture_incident("custom", expected_label="privacy_rob", save=True, library_dir=tmp_path / "rob")
    assert rob_cap["ok"] is True
    rob_clip = IncidentClip.from_dict(rob_cap["clip"])
    mcap_exp = rob_adp.export_mcap_bundle(rob_clip, tmp_path / "rob_mcap", include_dm_anim=True)
    assert mcap_exp["zero_media_verified"] is True

    # 4) ui_agent with hostile screenshots, password inputs, API tokens, credit card, cookies
    ui_ring = BlackBoxRing(maxlen=32, adapter=UiAgentAdapter())
    ui_ring.record(
        {
            "screenshot": b"\x89PNG_RAW_PIXEL_BUFFER",
            "screenshot_b64": "data:image/png;base64,SECRET_PNG_BASE64_DATA",
            "cookies": "SESSION_COOKIE_ABCDEF",
            "api_key": "fake-api-key-sentinel-xyz789",
            "dom_snapshot": {
                "viewport": {"vw": 1280, "vh": 720},
                "elements": [
                    {
                        "tag": "input",
                        "type": "password",
                        "id": "account_password",
                        "name": "password",
                        "value": "Hunter2!TopSecretPass99",
                        "text": "Hunter2!TopSecretPass99",
                        "rect": [40, 80, 240, 32],
                    },
                    {
                        "tag": "input",
                        "type": "text",
                        "id": "credit_card_number",
                        "value": "4111-1111-1111-4242",
                        "rect": [40, 130, 240, 32],
                    },
                    {
                        "tag": "button",
                        "id": "pay-now",
                        "text": "fake-api-key-sentinel-xyz789",
                        "rect": [40, 180, 120, 36],
                    },
                ],
            },
        },
        {
            "dispatched_actions": [
                {
                    "action": "fill",
                    "selector": "#account_password",
                    "value": "Hunter2!TopSecretPass99",
                    "password": "Hunter2!TopSecretPass99",
                    "api_key": "fake-api-key-sentinel-xyz789",
                    "confidence": 0.95,
                }
            ]
        },
        t_mono=40.0,
    )
    ui_cap = ui_ring.capture_incident("custom", expected_label="privacy_ui", save=True, library_dir=tmp_path / "ui")
    assert ui_cap["ok"] is True

    # Verify EVERY serialized file on disk across all 4 adapters + MCAP + DM-Anim + Receipts!
    written_files = list(tmp_path.rglob("*.json")) + list(tmp_path.rglob("*.jsonl"))
    assert len(written_files) >= 11
    for path in written_files:
        raw_text = path.read_text(encoding="utf-8")
        for sentinel in secret_sentinels:
            assert sentinel not in raw_text, f"PRIVACY LEAK: {sentinel!r} found in {path}"
        if path.suffix == ".json":
            parsed = json.loads(raw_text)
            violations = find_media_violations(parsed)
            assert violations == [], f"Media violations in {path}: {violations}"
            if path.name.endswith(".receipt.json"):
                ver = verify_receipt(load_receipt(path))
                assert ver["ok"] is True
                assert ver["zero_media_ok"] is True
                assert ver["content_ok"] is True
        else:
            for line in raw_text.splitlines():
                if line.strip():
                    assert find_media_violations(json.loads(line)) == []


def test_diagnose_clips_integrates_all_adapters() -> None:
    """Confirm `diagnose_clips` invokes domain-specific `diagnose_finding` on all 4 adapters."""
    awxr_d = diagnose_clips([_make_awxr_pinch_clip("diag_awxr", pinch_ratio=0.38)], adapter="awxr")
    assert any(f["category"] == "missed_pinch_click" for f in awxr_d["findings"])

    voice_clip = IncidentClip(
        id="diag_voice",
        label="wake",
        incident_kind="missed",
        adapter="voice",
        expected_actions=["voice.wake"],
        frames=[{"t": 0.04, "signals": {"vad_prob": 0.80, "rms_energy": 0.15, "wakeword_score": 0.62}}],
    )
    voice_d = diagnose_clips([voice_clip], adapter="voice")
    assert any(f["category"] == "missed_wakeword" for f in voice_d["findings"])

    rob_clip = IncidentClip(
        id="diag_rob",
        label="slip",
        incident_kind="missed",
        adapter="robotics_mcap",
        expected_actions=["gripper.regrasp"],
        frames=[{"t": 0.04, "signals": {"joint_angles": {"j0": 0.1}, "gripper_slip": 0.12}}],
    )
    rob_d = diagnose_clips([rob_clip], adapter="robotics_mcap")
    assert any(f["category"] == "missed_gripper_slip" for f in rob_d["findings"])

    ui_clip = IncidentClip(
        id="diag_ui",
        label="misclick",
        incident_kind="false_positive",
        adapter="ui_agent",
        negative=True,
        forbidden_actions=["click"],
        frames=[{"t": 0.0, "signals": {"tree_hash": "z1", "nodes": [{"node_id": "#x", "bounds": [0, 0, 100, 40]}], "dispatched": [{"action": "click", "target_id": "#x", "confidence": 0.70}]}}],
    )
    ui_d = diagnose_clips([ui_clip], adapter="ui_agent")
    assert any(f["category"] == "forbidden_ui_action_dispatch" for f in ui_d["findings"])
