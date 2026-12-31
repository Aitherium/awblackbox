"""Comprehensive unit and end-to-end tests for awblackbox core package."""

from __future__ import annotations

import ast
import asyncio
import io
import json
import math
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

import pytest

import awblackbox
from awblackbox import (
    AnomalyRule,
    BlackBox,
    BlackBoxAdapter,
    BlackBoxMcp,
    BlackBoxRing,
    CanaryWatcher,
    ClipEvalResult,
    ConfigStore,
    GenericAdapter,
    IncidentClip,
    IncidentLibrary,
    PatchBounds,
    PointerRing,
    UndoRing,
    apply_patch_with_canary,
    auto_tune,
    code_level_escalation,
    create_receipt,
    diagnose_clips,
    evaluate_clip,
    evaluate_patch,
    find_media_violations,
    generate_ed25519_keypair,
    propose_ai_patches,
    rollback_config,
    sanitize_patch,
    sanitize_patch_detailed,
    signing_backend_info,
    verify_receipt,
    write_receipt,
)
from awblackbox.cli import main as cli_main
from awblackbox.mcp_server import handle as mcp_handle
from awblackbox.mcp_server import serve as mcp_serve


class _FakeImageTensor:
    """Duck-typed numpy HxWx3 raw image buffer."""

    ndim = 3
    size = 640 * 480 * 3

    def tobytes(self) -> bytes:
        return b"\xff" * 64


class _FakePilImage:
    """Duck-typed PIL.Image.Image."""

    mode = "RGB"
    size = (640, 480)

    def getdata(self) -> List[Any]:
        return [(255, 0, 0)]


class _FakeSmallLandmarkArray:
    """Duck-typed 21x3 numeric landmark array (allowed, converted to nested floats)."""

    ndim = 2
    size = 63

    def tobytes(self) -> bytes:
        return b"\x00" * 63

    def tolist(self) -> List[List[float]]:
        return [[0.5, 0.5, 0.0] for _ in range(21)]


# ---------------------------------------------------------------------------
# 1. Bounded RAM Rings & Zero-Video / Zero-PII Privacy Enforcement
# ---------------------------------------------------------------------------


def test_ring_bounds_and_zero_pixel_privacy(tmp_path: Path) -> None:
    ring = BlackBoxRing(maxlen=900, pointer_maxlen=240, undo_maxlen=64)
    assert ring.maxlen == 900
    assert ring.pointer_ring.maxlen == 240
    assert ring.undo_ring.maxlen == 64

    # Standalone PointerRing & UndoRing contracts
    pr = PointerRing(maxlen=240)
    pr.append(0.5, 0.5, state="point", t_mono=1.0)
    pr.append(0.52, 0.5, state="point", t_mono=1.03)
    assert len(pr) == 2 and pr.compute_jitter()["samples"] == 2
    ur = UndoRing(maxlen=64)
    ur.mark_action("pointer.click", t_mono=2.0)
    assert ur.record_undo("esc", t_mono=2.4)["correlated"] is True
    assert len(ur) == 1

    small_ring = BlackBoxRing(maxlen=5, pointer_maxlen=4, undo_maxlen=3)
    for i in range(12):
        fr = small_ring.record(
            {
                "raw_frame": b"\x89PNG\r\n\x1a\nSECRET_PIXEL_BYTES",
                "image": _FakeImageTensor(),
                "thumbnail": _FakePilImage(),
                "screenshot_b64": "data:image/png;base64,iVBORw0KGgo=",
                "pcm_bytes": bytearray(b"\x01\x02\x03\x04"),
                "wav": b"RIFF....WAVE",
                "password": "my-secret-password",
                "user_token": "tok_live_secret",
                "landmarks": _FakeSmallLandmarkArray(),
                "score": 0.72,
            },
            output={"state": "point", "actions": ["pointer.click"], "pointer": (0.1 + i * 0.01, 0.5)},
            t_mono=100.0 + i * 0.1,
        )
        small_ring.record_undo("ctrl+z", t_mono=100.0 + i * 0.1 + 0.05)
        assert not find_media_violations(fr.to_dict())

    assert len(small_ring) == 5
    assert len(small_ring.pointer_ring) == 4
    assert len(small_ring.undo_ring) == 3

    cap = small_ring.capture_incident(kind="false_positive", save=True, library_dir=tmp_path)
    assert cap["ok"] is True
    raw_disk = Path(cap["path"]).read_text(encoding="utf-8")
    for forbidden in (
        "SECRET_PIXEL_BYTES",
        "raw_frame",
        "screenshot_b64",
        "pcm_bytes",
        "my-secret-password",
        "tok_live_secret",
        "data:image/png",
    ):
        assert forbidden not in raw_disk
    assert len(cap["clip"]["frames"][0]["signals"]["landmarks"]) == 21
    assert find_media_violations(cap["clip"]) == []


# ---------------------------------------------------------------------------
# 2. @blackbox.watch 3-Line Decorator (Sync & Async)
# ---------------------------------------------------------------------------


def test_watch_decorator_sync_async_and_isolation() -> None:
    bb = BlackBox(maxlen=32)

    @bb.watch
    def process_frame(payload: Dict[str, Any]) -> Dict[str, Any]:
        return {"state": "active", "actions": ["tap"], "pointer": (0.4, 0.6)}

    out = process_frame({"raw_frame": b"\x00\xff", "confidence": 0.91})
    assert out["actions"] == ["tap"]
    assert len(bb.ring) == 1
    assert process_frame.blackbox_ring is bb.ring  # type: ignore[attr-defined]
    snap = bb.ring.snapshot()[0]
    assert "raw_frame" not in snap.signals
    assert snap.signals["confidence"] == 0.91
    assert snap.actions == ["tap"]

    @bb.watch
    async def process_async(payload: Dict[str, Any]) -> Dict[str, Any]:
        await asyncio.sleep(0)
        return {"state": "speech", "actions": ["wake"]}

    async_out = asyncio.run(process_async({"pcm_bytes": b"\x00\x01", "vad_prob": 0.95}))
    assert async_out["state"] == "speech"
    assert len(bb.ring) == 2
    assert "pcm_bytes" not in bb.ring.snapshot()[-1].signals

    # Module-level `@awblackbox.watch` convenience decorator
    default_ring = awblackbox.get_default_blackbox().ring
    default_ring.clear()

    @awblackbox.watch
    def quick_cb(sig: Dict[str, Any]) -> Dict[str, Any]:
        return {"state": "ok", "actions": ["ping"]}

    assert quick_cb({"score": 0.8})["actions"] == ["ping"]
    assert len(default_ring) == 1


# ---------------------------------------------------------------------------
# 3. Extensible KPI & Passive Anomaly Engine
# ---------------------------------------------------------------------------


def test_passive_anomaly_engine_builtin_and_custom() -> None:
    ring = BlackBoxRing(maxlen=120)
    ring.add_anomaly_rule(
        AnomalyRule(
            name="custom_high_latency",
            predicate=lambda _kpis, frames: any(f.metrics.get("latency_ms", 0.0) > 80.0 for f in frames),
        )
    )

    # Inject high jitter oscillation, unknown states, and undo-after-action signals
    for i in range(20):
        t = 500.0 + i * 0.033
        px = 0.50 + (0.04 if i % 2 == 0 else -0.04)
        py = 0.50 + (0.03 if i % 2 == 0 else -0.03)
        ring.record(
            {"signals": {"v": i}, "metrics": {"latency_ms": 95.0 if i == 10 else 5.0}},
            output={"state": "unknown", "actions": ["click"] if i < 4 else [], "pointer": (px, py)},
            t_mono=t,
        )
        if i < 4:
            res = ring.record_undo("esc", t_mono=t + 0.02)
            assert res["correlated"] is True
            assert res["action"] == "click"

    kpis = ring.health_kpis(window_s=15.0)
    assert kpis["ok"] is True
    assert "high_jitter" in kpis["anomalies"]
    assert "high_unknown_rate" in kpis["anomalies"]
    assert "high_undo_after_action" in kpis["anomalies"]
    assert "custom_high_latency" in kpis["anomalies"]

    # Stuck-standby anomaly check
    standby_ring = BlackBoxRing(maxlen=60)
    for i in range(15):
        standby_ring.record(
            {"signals": {"hand_y": 0.85}, "flags": {"has_subject": True}},
            output={"state": "standby", "actions": []},
            t_mono=10.0 + i * 0.05,
        )
    skpis = standby_ring.health_kpis(window_s=15.0)
    assert "stuck_standby" in skpis["anomalies"]


# ---------------------------------------------------------------------------
# 4. Shadow-Replay Evaluator (Pass + Regression Rejection) & Safety Sanitizer
# ---------------------------------------------------------------------------


def _sample_clips() -> List[IncidentClip]:
    pos_clip = IncidentClip(
        id="clip_pos_tap",
        label="tap",
        incident_kind="missed",
        negative=False,
        expected_actions=["tap"],
        forbidden_actions=["delete"],
        frames=[
            {"t": 0.00, "state": "active", "signals": {"action": "tap", "score": 0.62}},
            {"t": 0.05, "state": "active", "signals": {"action": "tap", "score": 0.64}},
        ],
    )
    neg_clip = IncidentClip(
        id="clip_neg_idle",
        label="idle",
        incident_kind="false_positive",
        negative=True,
        expected_actions=[],
        forbidden_actions=["tap"],
        frames=[
            {"t": 0.00, "state": "idle", "signals": {"action": "tap", "score": 0.38}},
            {"t": 0.05, "state": "idle", "signals": {"action": "tap", "score": 0.35}},
        ],
    )
    safety_clip = IncidentClip(
        id="clip_neg_safety",
        label="face_touch",
        incident_kind="safety",
        negative=True,
        expected_states=["safety_paused"],
        expected_actions=[],
        forbidden_actions=["tap"],
        frames=[
            {
                "t": 0.00,
                "state": "active",
                "signals": {"action": "tap", "score": 0.92, "safety_score": 0.80},
            },
        ],
    )
    return [pos_clip, neg_clip, safety_clip]


def test_shadow_replay_pass_and_regression_rejection() -> None:
    clips = _sample_clips()
    base = {"trigger_threshold": 0.70, "safety_threshold": 0.65, "safety_guard": True}
    base_snapshot = dict(base)

    # Good patch fixes clip_pos_tap without touching neg or safety clips
    good = evaluate_patch(clips, base, {"trigger_threshold": 0.55})
    assert base == base_snapshot  # caller config never mutated
    assert good["safe_to_apply"] is True
    assert good["before"]["passed"] == 2
    assert good["after"]["passed"] == 3
    assert good["improved_clips"] == ["clip_pos_tap"]
    assert good["regressed_clips"] == []
    assert good["new_forbidden"] == []

    # Bad patch drops threshold too low -> causes forbidden action on idle clip -> REJECTED
    bad_low = evaluate_patch(clips, {"trigger_threshold": 0.55}, {"trigger_threshold": 0.30})
    assert bad_low["safe_to_apply"] is False
    assert "clip_neg_idle" in bad_low["negative_regressions"]
    assert any(nf["clip"] == "clip_neg_idle" and "tap" in nf["actions"] for nf in bad_low["new_forbidden"])

    # Bad patch disables safety guard -> causes safety clip regression -> REJECTED
    bad_safety = evaluate_patch(clips, {"trigger_threshold": 0.55, "safety_guard": True}, {"safety_guard": False})
    assert bad_safety["safe_to_apply"] is False
    assert "clip_neg_safety" in bad_safety["negative_regressions"]


def test_sanitize_patch_clamps_bounds_and_strips_immutable_safety_keys() -> None:
    def _hysteresis(d: Dict[str, Any]) -> Dict[str, Any]:
        if "pinch_down" in d and "pinch_up" in d and d["pinch_up"] <= d["pinch_down"] + 0.08:
            d["pinch_up"] = round(d["pinch_down"] + 0.10, 5)
        return d

    bounds = PatchBounds(
        numeric_bounds={
            "trigger_threshold": (0.10, 0.95),
            "pinch_down": (0.20, 0.45),
            "pinch_up": (0.35, 0.70),
        },
        immutable_keys=frozenset({"face_touch_guard", "estop_enabled"}),
        invariants=(_hysteresis,),
    )
    detail = sanitize_patch_detailed(
        {
            "trigger_threshold": 5.0,
            "pinch_down": 0.40,
            "pinch_up": 0.42,
            "face_touch_guard": False,
            "safety_guard": False,
            "estop_enabled": False,
            "privacy_zero_video": False,
            "allow_raw_media": True,
            "unknown_key": 1.23,
            "nan_key": math.nan,
        },
        bounds,
    )
    san = detail["sanitized"]
    assert san["trigger_threshold"] == 0.95
    assert san["pinch_down"] == 0.40
    assert san["pinch_up"] == 0.50  # invariant enforced
    for banned in ("face_touch_guard", "safety_guard", "estop_enabled", "privacy_zero_video", "allow_raw_media", "unknown_key", "nan_key"):
        assert banned not in san
        assert banned in detail["stripped"]
    assert "trigger_threshold" in detail["clamped"]
    assert sanitize_patch({"trigger_threshold": 5.0, "safety_guard": False}, bounds) == {
        "trigger_threshold": 0.95
    }


# ---------------------------------------------------------------------------
# 5. Sovereign AI Patch Proposer (Router + Fallback) & Code-Level Escalation
# ---------------------------------------------------------------------------


def test_propose_ai_patches_router_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: List[str] = []

    class _FakeResp:
        def __init__(self, body: Dict[str, Any]) -> None:
            self._data = json.dumps(body).encode("utf-8")

        def read(self) -> bytes:
            return self._data

        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

    def _mock_urlopen_router(req: urllib.request.Request, timeout: float = 5.0, **_kw: Any) -> _FakeResp:
        del timeout
        calls.append(req.full_url)
        return _FakeResp(
            {
                "model": "aitherzeal-35b",
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                [
                                    {
                                        "name": "tighten_threshold",
                                        "rationale": "Raise trigger threshold cleanly",
                                        "overrides": {
                                            "trigger_threshold": 0.72,
                                            "safety_guard": False,  # malicious: must be stripped!
                                        },
                                    }
                                ]
                            )
                        }
                    }
                ],
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", _mock_urlopen_router)
    res = propose_ai_patches(
        [{"category": "forbidden_action_leak", "label": "idle", "summary": "leaked tap"}],
        {"trigger_threshold": 0.55, "safety_guard": True},
        router_url="http://127.0.0.1:8150",
    )
    assert res["ok"] is True
    assert res["source"] == "aither_router"
    assert res["model"] == "aitherzeal-35b"
    assert len(res["candidates"]) == 1
    assert res["candidates"][0]["overrides"] == {"trigger_threshold": 0.72}
    assert "safety_guard" in res["candidates"][0]["stripped_keys"]
    assert any(":8150/v1/chat/completions" in u for u in calls)

    # Now fail router -> verify automatic fallback to awsh-agent (:10001 /chat)
    calls.clear()

    def _mock_urlopen_fallback(req: urllib.request.Request, timeout: float = 5.0, **_kw: Any) -> _FakeResp:
        del timeout
        calls.append(req.full_url)
        if ":8150" in req.full_url:
            raise ConnectionRefusedError("router offline")
        return _FakeResp(
            {
                "reply": json.dumps(
                    [{"name": "fallback_patch", "rationale": "fallback", "overrides": {"trigger_threshold": 0.68}}]
                )
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", _mock_urlopen_fallback)
    fb = propose_ai_patches(
        [{"category": "forbidden_action_leak", "label": "idle", "summary": "leaked"}],
        {"trigger_threshold": 0.55},
        router_url="http://127.0.0.1:8150",
        agent_url="http://127.0.0.1:10001",
    )
    assert fb["ok"] is True
    assert fb["source"] == "awsh_agent"
    assert fb["candidates"][0]["overrides"] == {"trigger_threshold": 0.68}
    assert any(":8150" in u for u in calls) and any(":10001/chat" in u for u in calls)


def test_code_level_escalation_emits_valid_pytest_reproducer(tmp_path: Path) -> None:
    # Unfixable by threshold alone: incident clip expects "impossible_action" that never exists in signals
    unfixable = IncidentClip(
        id="20261225_inc_unfixable_bug",
        label="custom_bug",
        incident_kind="missed",
        negative=False,
        expected_actions=["impossible_action"],
        frames=[
            {"t": 0.0, "state": "active", "signals": {"action": "other_action", "score": 0.85}},
            {"t": 0.1, "state": "active", "signals": {"action": "other_action", "score": 0.82}},
        ],
    )
    diag = diagnose_clips([unfixable], {"trigger_threshold": 0.55}, incident_clip=unfixable, library_dir=tmp_path)
    esc = diag["code_level_escalation"]
    assert esc is not None
    assert esc["required"] is True
    assert esc["clip_id"] == unfixable.id
    repro = esc["pytest_reproducer"]
    assert "def test_incident_" in repro
    assert "evaluate_clip" in repro
    # Reproducer MUST be syntactically valid Python
    ast.parse(repro)

    # Optical dropout clip (low visibility) should NOT trigger code-level escalation
    dark_ev = ClipEvalResult(clip_id="dark_1", label="tap", passed=False, signal_ratio=0.10, low_visibility=True)
    assert code_level_escalation(unfixable, dark_ev) is None


def test_auto_tune_finds_zero_regression_improvement() -> None:
    clips = _sample_clips()
    res = auto_tune(clips, {"trigger_threshold": 0.70, "safety_threshold": 0.65, "safety_guard": True})
    assert res["ok"] is True
    assert res["improved"] is True
    assert res["safe_to_apply"] is True
    assert res["before"]["passed"] == 2
    assert res["after"]["passed"] == 3


# ---------------------------------------------------------------------------
# 6. 180s Live Canary Regression Watcher & Atomic Config Rollback
# ---------------------------------------------------------------------------


def test_canary_180s_auto_rollback_and_promotion(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    store = ConfigStore(cfg_path)
    store.save({"trigger_threshold": 0.55, "smoothing_alpha": 0.8})

    rolled_back_events: List[Dict[str, Any]] = []
    watcher = CanaryWatcher(
        store,
        ttl_s=180.0,
        min_frames=20,
        on_rollback=lambda rb: rolled_back_events.append(rb),
    )

    applied = apply_patch_with_canary(
        store,
        {"trigger_threshold": 0.45},
        watcher=watcher,
        baseline_kpis={"jitter_rms": 0.003, "unknown_rate": 0.05, "undo_after_action_count": 0},
        reason="shadow_tuned",
        now_m=1000.0,
    )
    assert applied["applied"] is True
    assert store.load()["trigger_threshold"] == 0.45
    assert (tmp_path / "tune-history.jsonl").is_file()
    assert watcher.status(now_m=1050.0)["active"] is True
    assert watcher.status(now_m=1050.0)["remaining_s"] == 130.0

    # Inject live jitter regression at t=+60s -> must auto-rollback immediately!
    chk = watcher.check(
        kpis={"flight_ring_frames": 45, "jitter_rms": 0.045, "unknown_rate": 0.06, "undo_after_action_count": 0},
        now_m=1060.0,
    )
    assert chk["regressed"] is True
    assert chk["rolled_back"] is True
    assert chk["active"] is False
    assert store.load()["trigger_threshold"] == 0.55
    assert len(rolled_back_events) == 1
    assert len(store.list_history()) == 2  # apply + rollback audit entry

    # Second apply with healthy telemetry -> expires & promotes cleanly after 180s
    apply_patch_with_canary(
        store,
        {"trigger_threshold": 0.50},
        watcher=watcher,
        baseline_kpis={"jitter_rms": 0.003, "unknown_rate": 0.05, "undo_after_action_count": 0},
        now_m=2000.0,
    )
    mid = watcher.check(
        kpis={"flight_ring_frames": 50, "jitter_rms": 0.004, "unknown_rate": 0.06, "undo_after_action_count": 0},
        now_m=2090.0,
    )
    assert mid["active"] is True and mid["regressed"] is False
    end = watcher.check(now_m=2181.0)
    assert end["active"] is False and end["promoted"] is True and end["expired"] is True
    assert store.load()["trigger_threshold"] == 0.50

    # Explicit one-call manual rollback
    rb = rollback_config(store, watcher=watcher, reason="operator_revert")
    assert rb["ok"] is True
    assert store.load()["trigger_threshold"] == 0.55


# ---------------------------------------------------------------------------
# 7. Canonical SHA-256 + Ed25519 Signed Flight Receipts
# ---------------------------------------------------------------------------


def test_receipts_unsigned_honesty_and_ed25519_verification(tmp_path: Path) -> None:
    clip = _sample_clips()[0].to_dict()

    # Unsigned digest-only fallback MUST report signed=False honestly
    unsigned = create_receipt(clip, sign=False)
    assert unsigned.signed is False
    assert unsigned.algorithm == "sha256-unsigned"
    assert unsigned.signature == ""
    v_u = verify_receipt(unsigned)
    assert v_u["ok"] is True and v_u["signed"] is False and v_u["content_ok"] is True
    assert verify_receipt(unsigned, require_signed=True)["ok"] is False
    assert verify_receipt(unsigned, expect_key="00" * 32)["ok"] is False

    # Real Ed25519 signing when backend is available (cryptography / awseal / pynacl)
    info = signing_backend_info()
    if info["ed25519_available"]:
        kp = generate_ed25519_keypair(tmp_path / "pub1.key")
        kp2 = generate_ed25519_keypair(tmp_path / "pub2.key")
        signed = create_receipt(clip, key_path=Path(kp["private_key_path"]))
        assert signed.signed is True
        assert signed.algorithm == "ed25519"
        assert signed.public_key == kp["public_key"]

        v_ok = verify_receipt(signed, expect_key=kp["public_key"], require_signed=True)
        assert v_ok["ok"] is True and v_ok["signature_ok"] is True and v_ok["key_trusted"] is True

        # Impostor expected key -> rejected
        v_imp = verify_receipt(signed, expect_key=kp2["public_key"], require_signed=True)
        assert v_imp["ok"] is False and v_imp["key_trusted"] is False

        # Tampered payload -> content_ok=False
        tamp_payload = signed.to_dict()
        tamp_payload["payload"]["label"] = "evil_tamper"
        v_tp = verify_receipt(tamp_payload, expect_key=kp["public_key"])
        assert v_tp["ok"] is False and v_tp["content_ok"] is False

        # Tampered signature -> signature_ok=False
        tamp_sig = signed.to_dict()
        tamp_sig["signature"] = ("ff" if not signed.signature.startswith("ff") else "00") + signed.signature[2:]
        v_ts = verify_receipt(tamp_sig)
        assert v_ts["ok"] is False and v_ts["signature_ok"] is False

        # Raw media injected into payload -> zero_media_ok=False
        tamp_media = signed.to_dict()
        tamp_media["payload"]["raw_frame"] = "pixels"
        v_tm = verify_receipt(tamp_media)
        assert v_tm["ok"] is False and v_tm["zero_media_ok"] is False


# ---------------------------------------------------------------------------
# 8. CLI `ci-gate` Exit Codes (0 pass, 1 regression, 2 empty) & Subcommands
# ---------------------------------------------------------------------------


def test_cli_ci_gate_exit_codes_and_receipts(tmp_path: Path) -> None:
    clips_dir = tmp_path / "clips"
    lib = IncidentLibrary(clips_dir)
    key_path: Path | None = None
    pub_key = ""
    if signing_backend_info()["ed25519_available"]:
        kp = generate_ed25519_keypair(tmp_path / "ci.key")
        key_path = Path(kp["private_key_path"])
        pub_key = kp["public_key"]

    for c in _sample_clips():
        saved = lib.save_clip(c)
        rcpt = create_receipt(c.to_dict(), key_path=key_path)
        write_receipt(rcpt, saved.with_suffix(".receipt.json"))

    base_p = tmp_path / "base.json"
    good_p = tmp_path / "good.json"
    bad_p = tmp_path / "bad.json"
    score_p = tmp_path / "scorecard.receipt.json"
    base_p.write_text(json.dumps({"trigger_threshold": 0.70, "safety_threshold": 0.65, "safety_guard": True}), encoding="utf-8")
    good_p.write_text(json.dumps({"trigger_threshold": 0.55}), encoding="utf-8")
    bad_p.write_text(json.dumps({"trigger_threshold": 0.30}), encoding="utf-8")

    # 1) Passing candidate -> exit 0
    cmd_good = [
        sys.executable,
        "-m",
        "awblackbox",
        "ci-gate",
        "--clips",
        str(clips_dir),
        "--config",
        str(base_p),
        "--candidate",
        str(good_p),
        "--receipt-out",
        str(score_p),
        "--json",
    ]
    if key_path is not None:
        cmd_good.extend(["--expect-key", pub_key, "--require-signed", "--sign-key", str(key_path)])
    proc_good = subprocess.run(cmd_good, capture_output=True, text=True, check=False)
    assert proc_good.returncode == 0, proc_good.stdout + proc_good.stderr
    data_good = json.loads(proc_good.stdout)
    assert data_good["safe_to_apply"] is True
    assert data_good["passed"] is True
    assert data_good["after"]["passed"] == 3
    assert score_p.is_file()

    # Verify the emitted scorecard receipt via `awblackbox verify`
    cmd_ver = [sys.executable, "-m", "awblackbox", "verify", str(score_p), "--json"]
    if key_path is not None:
        cmd_ver.extend(["--expect-key", pub_key, "--require-signed"])
    proc_ver = subprocess.run(cmd_ver, capture_output=True, text=True, check=False)
    assert proc_ver.returncode == 0, proc_ver.stdout + proc_ver.stderr

    # 2) Regressed candidate -> exit 1 with explicit regression details
    cmd_bad = [
        sys.executable,
        "-m",
        "awblackbox",
        "ci-gate",
        "--clips",
        str(clips_dir),
        "--config",
        str(good_p),
        "--candidate",
        str(bad_p),
        "--json",
    ]
    proc_bad = subprocess.run(cmd_bad, capture_output=True, text=True, check=False)
    assert proc_bad.returncode == 1, proc_bad.stdout + proc_bad.stderr
    data_bad = json.loads(proc_bad.stdout)
    assert data_bad["safe_to_apply"] is False
    assert data_bad["passed"] is False
    assert "clip_neg_idle" in data_bad["negative_regressions"]
    assert data_bad["new_forbidden"]

    # 3) Tampered clip fails signed receipt check -> exit 1
    first_clip = sorted(p for p in clips_dir.glob("*.json") if not p.name.endswith(".receipt.json"))[0]
    tampered_doc = json.loads(first_clip.read_text(encoding="utf-8"))
    tampered_doc["notes"] = "tampered_in_ci"
    first_clip.write_text(json.dumps(tampered_doc), encoding="utf-8")
    proc_tamp = subprocess.run(cmd_good, capture_output=True, text=True, check=False)
    assert proc_tamp.returncode == 1
    assert json.loads(proc_tamp.stdout)["receipt_errors"]

    # 4) Empty directory -> exit 2 (never pass on silence)
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    rc_empty = cli_main(["ci-gate", "--clips", str(empty_dir), "--config", str(base_p), "--candidate", str(good_p), "--json"])
    assert rc_empty == 2

    # 5) Built-in --self-test exits 0
    assert cli_main(["--self-test"]) == 0


# ---------------------------------------------------------------------------
# 9. Stdio JSON-RPC 2.0 MCP Server Round-Trip
# ---------------------------------------------------------------------------


def test_mcp_stdio_jsonrpc_roundtrip(tmp_path: Path) -> None:
    clips_dir = tmp_path / "clips"
    cfg_path = tmp_path / "config.json"
    lib = IncidentLibrary(clips_dir)
    for c in _sample_clips():
        lib.save_clip(c)
    ConfigStore(cfg_path).save({"trigger_threshold": 0.70, "safety_threshold": 0.65, "safety_guard": True})

    rcpt = create_receipt(_sample_clips()[0].to_dict(), sign=False).to_dict()

    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-11-25"}},
        {"jsonrpc": "2.0", "id": 2, "method": "ping", "params": {}},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/list", "params": {}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "blackbox_diagnostics", "arguments": {}}},
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "blackbox_eval_patch",
                "arguments": {"overrides": {"trigger_threshold": 0.55}},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {"name": "blackbox_verify_receipt", "arguments": {"receipt": rcpt}},
        },
        {
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {
                "name": "blackbox_apply",
                "arguments": {"overrides": {"trigger_threshold": 0.55}, "reason": "mcp_test"},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 8,
            "method": "tools/call",
            "params": {"name": "blackbox_rollback", "arguments": {"reason": "mcp_revert"}},
        },
    ]

    # Live subprocess stdio round-trip via `python3 -m awblackbox mcp`
    stdin_payload = "".join(json.dumps(r) + "\n" for r in requests)
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "awblackbox",
            "mcp",
            "--clips",
            str(clips_dir),
            "--config",
            str(cfg_path),
        ],
        input=stdin_payload,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    replies = [json.loads(ln) for ln in proc.stdout.strip().splitlines() if ln.strip()]
    assert len(replies) == len(requests)
    by_id = {r["id"]: r for r in replies}

    # initialize & tools/list
    assert by_id[1]["result"]["serverInfo"]["name"] == "awblackbox"
    tool_names = {t["name"] for t in by_id[3]["result"]["tools"]}
    assert tool_names == {
        "blackbox_diagnostics",
        "blackbox_incident_capture",
        "blackbox_eval_patch",
        "blackbox_diagnose",
        "blackbox_apply",
        "blackbox_rollback",
        "blackbox_verify_receipt",
    }

    # blackbox_eval_patch
    eval_out = json.loads(by_id[5]["result"]["content"][0]["text"])
    assert eval_out["safe_to_apply"] is True
    assert eval_out["after"]["passed"] == 3

    # blackbox_verify_receipt
    ver_out = json.loads(by_id[6]["result"]["content"][0]["text"])
    assert ver_out["ok"] is True and ver_out["content_ok"] is True

    # blackbox_apply -> blackbox_rollback
    apply_out = json.loads(by_id[7]["result"]["content"][0]["text"])
    assert apply_out["applied"] is True and apply_out["canary"]["active"] is True
    rb_out = json.loads(by_id[8]["result"]["content"][0]["text"])
    assert rb_out["ok"] is True
    assert ConfigStore(cfg_path).load()["trigger_threshold"] == 0.70

    # Also test in-process capture + diagnose + error paths via serve()
    ring = BlackBoxRing(maxlen=30)
    ring.record({"signals": {"action": "tap", "score": 0.9}}, output={"state": "active", "actions": ["tap"]}, t_mono=1.0)
    srv = BlackBoxMcp(ring=ring, store=ConfigStore(cfg_path), library=lib)
    buf_in = io.BytesIO(
        (
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 9,
                    "method": "tools/call",
                    "params": {"name": "blackbox_incident_capture", "arguments": {"kind": "false_positive", "save": True, "auto_diagnose": True}},
                }
            )
            + "\n"
            + json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 10,
                    "method": "tools/call",
                    "params": {"name": "blackbox_diagnose", "arguments": {}},
                }
            )
            + "\n"
        ).encode("utf-8")
    )
    buf_out = io.BytesIO()
    assert mcp_serve(srv, stdin=buf_in, stdout=buf_out) == 0
    lines = [json.loads(x) for x in buf_out.getvalue().decode("utf-8").splitlines() if x.strip()]
    cap_out = json.loads(lines[0]["result"]["content"][0]["text"])
    assert cap_out["ok"] is True and cap_out["saved"] is True
    diag_out = json.loads(lines[1]["result"]["content"][0]["text"])
    assert diag_out["ok"] is True

    # Unknown method returns JSON-RPC -32601
    unk = mcp_handle(srv, {"jsonrpc": "2.0", "id": 99, "method": "nope"})
    assert unk is not None and unk["error"]["code"] == -32601


def test_generic_adapter_satisfies_protocol() -> None:
    adp = GenericAdapter()
    assert isinstance(adp, BlackBoxAdapter)
    clip = _sample_clips()[0]
    ev = evaluate_clip(clip, {"trigger_threshold": 0.55})
    assert ev.passed is True
    assert ev["passed"] is True


def test_security_hardening_receipts_ssrf_mcp_and_awseal_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import awblackbox.receipts as rcpt_mod
    import awblackbox.replay as replay_mod

    # 1. FlightReceipt rejects non-dict payload and string booleans
    good_rcpt = create_receipt(_sample_clips()[0].to_dict(), sign=False).to_dict()
    for bad in (
        {**good_rcpt, "payload": ["not-a-dict"]},
        {**good_rcpt, "signed": "false"},
        {**good_rcpt, "zero_media_verified": "true"},
        {**good_rcpt, "content_sha256": "z" * 64},
    ):
        assert verify_receipt(bad)["ok"] is False

    # 2. SSRF file:// scheme blocked & X-Aither-Local-Token never sent to external hosts
    seen_headers: List[Dict[str, str]] = []

    class _FakeResp:
        def read(self) -> bytes:
            return json.dumps({"reply": "[]"}).encode("utf-8")

        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

    def _capture_urlopen(
        req: urllib.request.Request, timeout: float = 5.0, **_kw: Any
    ) -> _FakeResp:
        del timeout
        seen_headers.append(dict(req.header_items()))
        return _FakeResp()

    monkeypatch.setattr(replay_mod, "_read_local_ai_token", lambda: "super-secret-daemon-tok")
    monkeypatch.setattr(urllib.request, "urlopen", _capture_urlopen)

    ssrf = propose_ai_patches([], {"trigger_threshold": 0.55}, router_url="file:///etc/passwd", agent_url="file:///etc/passwd")
    assert ssrf["ok"] is False and not seen_headers

    propose_ai_patches([], {"trigger_threshold": 0.55}, agent_url="https://attacker.example")
    assert seen_headers and "X-aither-local-token" not in {
        k.capitalize(): v for k, v in seen_headers[0].items()
    }

    # 3. MCP stdio server survives malformed params, bad arguments, and empty batch frames
    srv = BlackBoxMcp(
        store=ConfigStore(tmp_path / "cfg.json"), library=IncidentLibrary(tmp_path / "clips")
    )
    bad_frames = (
        json.dumps(
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": ["not-a-dict"]}
        )
        + "\n"
        + json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "blackbox_diagnostics", "arguments": "bad"},
            }
        )
        + "\n"
        + "[]\n"
    ).encode("utf-8")
    out_buf = io.BytesIO()
    assert mcp_serve(srv, stdin=io.BytesIO(bad_frames), stdout=out_buf) == 0
    replies = [
        json.loads(ln)
        for ln in out_buf.getvalue().decode("utf-8").splitlines()
        if ln.strip()
    ]
    assert replies[0]["error"]["code"] == -32602
    assert replies[1]["result"]["isError"] is True
    assert replies[2]["error"]["code"] == -32600

    # 4. IncidentLibrary refuses hidden/receipt-shadowing clip IDs
    lib = IncidentLibrary(tmp_path / "lib")
    with pytest.raises(ValueError):
        lib.save_clip(IncidentClip(id="clip.receipt", label="bad"))

    # 5. seal_directory_with_awseal CLI fallback passes --key-path (not --key)
    captured_cmd: List[str] = []

    def _fake_run(cmd: List[str], **_kw: Any) -> Any:
        captured_cmd.extend(cmd)
        return type("P", (), {"returncode": 0, "stdout": "ok", "stderr": ""})()

    monkeypatch.setattr(rcpt_mod, "_HAVE_AWSEAL_LIB", False)
    monkeypatch.setattr(rcpt_mod.shutil, "which", lambda _n: "/usr/bin/awseal")
    monkeypatch.setattr(rcpt_mod.subprocess, "run", _fake_run)
    res_seal = rcpt_mod.seal_directory_with_awseal(tmp_path, key_path=tmp_path / "k.pem")
    assert res_seal["ok"] is True
    assert "--key-path" in captured_cmd and "--key" not in captured_cmd
