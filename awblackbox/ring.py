"""awblackbox.ring — Zero-Video Bounded RAM Flight-Recorder Rings, Contracts & Decorator.

Stores ONLY structured, privacy-scrubbed numeric/symbolic perception telemetry
in bounded in-memory ring buffers. Raw video frames, images, PCM/WAV audio,
screenshots, and secret/password text are structurally hard-stripped before
entering memory and can never be persisted to disk or flight receipts.
"""

from __future__ import annotations

import collections
import functools
import inspect
import math
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    Any,
    Callable,
    Deque,
    Dict,
    FrozenSet,
    List,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    runtime_checkable,
)

CLIP_SCHEMA_VERSION = "awblackbox.clip/1"

#: Exact key names (case-insensitive) that are structurally banned from
#: FrameRecord, IncidentClip, and FlightReceipt payloads.
FORBIDDEN_MEDIA_KEYS: FrozenSet[str] = frozenset(
    {
        # Video / Image pixels
        "frame",
        "raw_frame",
        "image",
        "raw_image",
        "img",
        "rgb",
        "bgr",
        "rgba",
        "bgra",
        "yuv",
        "jpeg",
        "jpg",
        "png",
        "webp",
        "bmp",
        "pixels",
        "pixel_buffer",
        "screenshot",
        "raw_screenshot",
        "video",
        "raw_video",
        "video_bytes",
        "image_bytes",
        "frame_bytes",
        "image_b64",
        "frame_b64",
        "screenshot_b64",
        "thumbnail",
        # Audio PCM / WAV
        "audio",
        "raw_audio",
        "pcm",
        "pcm_bytes",
        "wav",
        "wav_bytes",
        "audio_bytes",
        "audio_chunk",
        "audio_buffer",
        "samples",
        "raw_samples",
        "waveform",
        "audio_b64",
        "mp3",
        "opus",
        "flac",
        "ogg",
        # Secret / PII input text
        "password",
        "passwd",
        "secret",
        "secret_text",
        "input_text",
        "raw_text",
        "typed_text",
        "keystrokes",
        "clipboard",
        "token",
        "access_token",
        "api_key",
        "auth_header",
        "authorization",
        "bearer",
        "credentials",
        "private_key",
        "signing_key",
        "cookie",
        "cookies",
        "ssn",
        "credit_card",
    }
)

_FORBIDDEN_KEY_SUFFIXES: Tuple[str, ...] = (
    "_bytes",
    "_b64",
    "_base64",
    "_pcm",
    "_wav",
    "_png",
    "_jpg",
    "_jpeg",
    "_rgb",
    "_bgr",
    "_rgba",
    "_bgra",
    "_yuv",
    "_pixels",
    "_pixel_buffer",
    "_screenshot",
    "_video",
    "_raw_audio",
    "_audio_raw",
    "_raw_frame",
    "_raw_image",
    "_password",
    "_passwd",
    "_secret",
    "_secret_text",
    "_secret_key",
    "_private_key",
    "_token",
    "_api_key",
    "_cookie",
    "_cookies",
)

_DATA_URI_MEDIA_PREFIXES: Tuple[str, ...] = (
    "data:image/",
    "data:audio/",
    "data:video/",
)

_CONTINUOUS_ACTIONS: FrozenSet[str] = frozenset(
    {
        "pointer.move",
        "pointer.rel",
        "cursor.move",
        "joint.stream",
        "pose.stream",
    }
)


def is_forbidden_media_key(key: str) -> bool:
    """Return True if a dictionary key names banned raw media or secret PII."""
    low = str(key or "").strip().lower()
    if not low:
        return False
    if low in FORBIDDEN_MEDIA_KEYS:
        return True
    return any(low.endswith(sfx) for sfx in _FORBIDDEN_KEY_SUFFIXES)


def _is_raw_media_value(val: Any) -> bool:
    """Return True if a value carries raw binary bytes, media data-URIs, or image/audio buffers."""
    if isinstance(val, (bytes, bytearray, memoryview)):
        return True
    if isinstance(val, str):
        low = val[:32].strip().lower()
        if any(low.startswith(pref) for pref in _DATA_URI_MEDIA_PREFIXES):
            return True
        return False
    # Duck-typed PIL.Image.Image
    if hasattr(val, "getdata") and hasattr(val, "mode") and hasattr(val, "size"):
        return True
    # Duck-typed numpy / torch tensor image or raw audio buffer
    if hasattr(val, "tobytes") and hasattr(val, "ndim"):
        try:
            ndim = int(getattr(val, "ndim"))
            size = int(getattr(val, "size", 0))
            if ndim >= 3 or size > 1024:
                return True
        except Exception:
            return True
    return False


def scrub_media_payload(
    obj: Any,
    *,
    stripped_out: Optional[List[str]] = None,
    _path: str = "",
) -> Any:
    """Deep-copy `obj` into a JSON-safe structure with all raw media and secret keys removed.

    Guarantees zero raw video frames, pixel arrays, PCM/WAV audio, data URIs,
    bytes objects, or password/secret fields survive into rings, clips, or receipts.
    """
    if obj is None or isinstance(obj, (bool, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else 0.0
    if isinstance(obj, str):
        if _is_raw_media_value(obj):
            if stripped_out is not None:
                stripped_out.append(_path or "<root>")
            return None
        return obj
    if _is_raw_media_value(obj):
        if stripped_out is not None:
            stripped_out.append(_path or "<root>")
        return None
    # Small numeric array (e.g. 21x3 hand landmarks or 47x3 skeleton) -> nested float lists
    if hasattr(obj, "tolist") and hasattr(obj, "ndim"):
        try:
            return scrub_media_payload(obj.tolist(), stripped_out=stripped_out, _path=_path)
        except Exception:
            if stripped_out is not None:
                stripped_out.append(_path or "<root>")
            return None
    if isinstance(obj, dict):
        cleaned: Dict[str, Any] = {}
        for raw_k, raw_v in obj.items():
            k = str(raw_k)
            child_path = f"{_path}.{k}" if _path else k
            if is_forbidden_media_key(k) or _is_raw_media_value(raw_v):
                if stripped_out is not None:
                    stripped_out.append(child_path)
                continue
            cleaned[k] = scrub_media_payload(raw_v, stripped_out=stripped_out, _path=child_path)
        return cleaned
    if isinstance(obj, (list, tuple)):
        out_list: List[Any] = []
        for idx, item in enumerate(obj):
            child_path = f"{_path}[{idx}]"
            if _is_raw_media_value(item):
                if stripped_out is not None:
                    stripped_out.append(child_path)
                continue
            out_list.append(scrub_media_payload(item, stripped_out=stripped_out, _path=child_path))
        return out_list
    if isinstance(obj, (set, frozenset)):
        return [
            scrub_media_payload(item, stripped_out=stripped_out, _path=_path)
            for item in sorted(obj, key=lambda x: str(x))
            if not _is_raw_media_value(item)
        ]
    # Fallback for lightweight custom objects: keep safe repr only if short, never binary dumps
    return str(obj)[:256]


def find_media_violations(obj: Any, _path: str = "") -> List[str]:
    """Return a list of zero-media privacy violations found anywhere inside `obj`."""
    violations: List[str] = []
    if isinstance(obj, (bytes, bytearray, memoryview)):
        violations.append(f"{_path or '<root>'}: raw binary bytes ({type(obj).__name__})")
        return violations
    if isinstance(obj, str):
        low = obj[:32].strip().lower()
        if any(low.startswith(pref) for pref in _DATA_URI_MEDIA_PREFIXES):
            violations.append(f"{_path or '<root>'}: inline media data-URI")
        return violations
    if _is_raw_media_value(obj):
        violations.append(f"{_path or '<root>'}: raw media buffer ({type(obj).__name__})")
        return violations
    if isinstance(obj, dict):
        for raw_k, raw_v in obj.items():
            k = str(raw_k)
            child = f"{_path}.{k}" if _path else k
            if is_forbidden_media_key(k):
                violations.append(f"{child}: forbidden media/secret key")
                continue
            violations.extend(find_media_violations(raw_v, child))
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            violations.extend(find_media_violations(item, f"{_path}[{idx}]"))
    return violations


def sanitize_slug(raw: str) -> str:
    """Produce a safe ASCII identifier slug for filenames and pytest function names."""
    slug = re.sub(r"[^a-zA-Z0-9_]+", "_", str(raw or "").strip().lower()).strip("_")
    if not slug:
        return "incident"
    if slug[0].isdigit():
        slug = f"inc_{slug}"
    return slug[:64]


# ---------------------------------------------------------------------------
# Core Data Contracts (shared across core-pkg, adapters, awpack, AgentVS)
# ---------------------------------------------------------------------------


@dataclass
class FrameRecord:
    """One zero-media structured perception/control telemetry frame."""

    t_mono: float
    ts: float
    state: str = "idle"
    signals: Dict[str, Any] = field(default_factory=dict)
    actions: List[str] = field(default_factory=list)
    events: List[Dict[str, Any]] = field(default_factory=list)
    pointer: Optional[Tuple[float, float]] = None
    metrics: Dict[str, float] = field(default_factory=dict)
    flags: Dict[str, bool] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.t_mono = float(self.t_mono)
        self.ts = float(self.ts)
        self.state = str(self.state or "idle")
        cleaned_signals = scrub_media_payload(self.signals)
        self.signals = cleaned_signals if isinstance(cleaned_signals, dict) else {}
        self.actions = [str(a) for a in (self.actions or []) if str(a)]
        cleaned_events = scrub_media_payload(self.events)
        self.events = (
            [ev for ev in cleaned_events if isinstance(ev, dict)]
            if isinstance(cleaned_events, list)
            else []
        )
        if self.pointer is not None:
            try:
                px, py = float(self.pointer[0]), float(self.pointer[1])
                self.pointer = (px, py) if (math.isfinite(px) and math.isfinite(py)) else None
            except Exception:
                self.pointer = None
        clean_metrics: Dict[str, float] = {}
        for k, v in (self.metrics or {}).items():
            if is_forbidden_media_key(str(k)) or isinstance(v, bool):
                continue
            try:
                fv = float(v)
                if math.isfinite(fv):
                    clean_metrics[str(k)] = fv
            except (TypeError, ValueError):
                continue
        self.metrics = clean_metrics
        self.flags = {
            str(k): bool(v)
            for k, v in (self.flags or {}).items()
            if not is_forbidden_media_key(str(k))
        }
        cleaned_meta = scrub_media_payload(self.meta)
        self.meta = cleaned_meta if isinstance(cleaned_meta, dict) else {}

    def to_dict(self, *, t0: Optional[float] = None) -> Dict[str, Any]:
        """Serialize to a clean JSON-ready dictionary (with relative `t` if `t0` given)."""
        rel_t = round(max(0.0, self.t_mono - float(t0)), 4) if t0 is not None else round(self.t_mono, 4)
        out: Dict[str, Any] = {
            "t": rel_t,
            "ts": round(self.ts, 3),
            "state": self.state,
            "signals": scrub_media_payload(self.signals),
            "actions": list(self.actions),
        }
        if self.events:
            out["events"] = scrub_media_payload(self.events)
        if self.pointer is not None:
            out["pointer"] = [round(self.pointer[0], 5), round(self.pointer[1], 5)]
        if self.metrics:
            out["metrics"] = dict(self.metrics)
        if self.flags:
            out["flags"] = dict(self.flags)
        if self.meta:
            out["meta"] = scrub_media_payload(self.meta)
        return out

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FrameRecord":
        """Reconstruct a scrubbed FrameRecord from a serialized dictionary."""
        d = data if isinstance(data, dict) else {}
        t_val = d.get("t_mono", d.get("t", 0.0))
        ts_val = d.get("ts", 0.0)
        ptr_raw = d.get("pointer")
        ptr: Optional[Tuple[float, float]] = None
        if isinstance(ptr_raw, (list, tuple)) and len(ptr_raw) >= 2:
            ptr = (float(ptr_raw[0]), float(ptr_raw[1]))
        return cls(
            t_mono=float(t_val or 0.0),
            ts=float(ts_val or 0.0),
            state=str(d.get("state") or d.get("pose") or "idle"),
            signals=dict(d.get("signals") or {}),
            actions=list(d.get("actions") or []),
            events=list(d.get("events") or []),
            pointer=ptr,
            metrics=dict(d.get("metrics") or {}),
            flags=dict(d.get("flags") or {}),
            meta=dict(d.get("meta") or {}),
        )


@dataclass
class IncidentClip:
    """Frozen, deterministic, replayable zero-media incident clip."""

    id: str
    label: str
    incident_kind: str = "false_positive"
    adapter: str = "generic"
    title: str = ""
    negative: bool = False
    expected_label: str = ""
    notes: str = ""
    recorded_at: float = field(default_factory=lambda: round(time.time(), 3))
    duration_s: float = 0.0
    fps_measured: float = 0.0
    expected_states: List[str] = field(default_factory=list)
    expected_actions: List[str] = field(default_factory=list)
    forbidden_actions: List[str] = field(default_factory=list)
    any_expected_action: bool = False
    observed_states: Dict[str, int] = field(default_factory=dict)
    observed_actions: Dict[str, int] = field(default_factory=dict)
    config_snapshot: Dict[str, Any] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)
    frames: List[Dict[str, Any]] = field(default_factory=list)
    schema_version: str = CLIP_SCHEMA_VERSION

    def __post_init__(self) -> None:
        self.id = str(self.id or "").strip() or f"{time.strftime('%Y%m%dT%H%M%S')}_{sanitize_slug(self.label)}"
        self.label = str(self.label or "incident")
        self.incident_kind = str(self.incident_kind or "false_positive")
        self.adapter = str(self.adapter or "generic")
        if not self.title:
            self.title = f"Incident ({self.incident_kind}): {self.label}"
        self.expected_states = [str(s) for s in (self.expected_states or [])]
        self.expected_actions = [str(a) for a in (self.expected_actions or [])]
        self.forbidden_actions = [str(a) for a in (self.forbidden_actions or [])]
        self.observed_states = {str(k): int(v) for k, v in (self.observed_states or {}).items()}
        self.observed_actions = {str(k): int(v) for k, v in (self.observed_actions or {}).items()}
        cleaned_cfg = scrub_media_payload(self.config_snapshot)
        self.config_snapshot = cleaned_cfg if isinstance(cleaned_cfg, dict) else {}
        cleaned_meta = scrub_media_payload(self.meta)
        self.meta = cleaned_meta if isinstance(cleaned_meta, dict) else {}
        cleaned_frames = scrub_media_payload(self.frames)
        self.frames = (
            [fr for fr in cleaned_frames if isinstance(fr, dict)]
            if isinstance(cleaned_frames, list)
            else []
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "id": self.id,
            "label": self.label,
            "title": self.title,
            "incident_kind": self.incident_kind,
            "adapter": self.adapter,
            "negative": bool(self.negative),
            "expected_label": self.expected_label,
            "notes": self.notes,
            "recorded_at": self.recorded_at,
            "duration_s": self.duration_s,
            "fps_measured": self.fps_measured,
            "expected_states": list(self.expected_states),
            "expected_actions": list(self.expected_actions),
            "forbidden_actions": list(self.forbidden_actions),
            "any_expected_action": bool(self.any_expected_action),
            "observed_states": dict(self.observed_states),
            "observed_actions": dict(self.observed_actions),
            "config_snapshot": scrub_media_payload(self.config_snapshot),
            "meta": scrub_media_payload(self.meta),
            "frames": scrub_media_payload(self.frames),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "IncidentClip":
        d = data if isinstance(data, dict) else {}
        exp_states = d.get("expected_states")
        if exp_states is None:
            exp_states = d.get("expected_poses") or []
        obs_states = d.get("observed_states")
        if obs_states is None:
            obs_states = d.get("observed_poses") or {}
        frames_raw = d.get("frames") or []
        frames_list: List[Dict[str, Any]] = []
        for fr in frames_raw:
            if isinstance(fr, FrameRecord):
                frames_list.append(fr.to_dict())
            elif isinstance(fr, dict):
                frames_list.append(fr)
        return cls(
            id=str(d.get("id") or ""),
            label=str(d.get("label") or "incident"),
            incident_kind=str(d.get("incident_kind") or "false_positive"),
            adapter=str(d.get("adapter") or "generic"),
            title=str(d.get("title") or ""),
            negative=bool(d.get("negative", False)),
            expected_label=str(d.get("expected_label") or ""),
            notes=str(d.get("notes") or ""),
            recorded_at=float(d.get("recorded_at") or round(time.time(), 3)),
            duration_s=float(d.get("duration_s") or 0.0),
            fps_measured=float(d.get("fps_measured") or 0.0),
            expected_states=list(exp_states),
            expected_actions=list(d.get("expected_actions") or []),
            forbidden_actions=list(d.get("forbidden_actions") or []),
            any_expected_action=bool(d.get("any_expected_action", False)),
            observed_states=dict(obs_states),
            observed_actions=dict(d.get("observed_actions") or {}),
            config_snapshot=dict(d.get("config_snapshot") or {}),
            meta=dict(d.get("meta") or {}),
            frames=frames_list,
            schema_version=str(d.get("schema_version") or CLIP_SCHEMA_VERSION),
        )


@dataclass
class ClipEvalResult:
    """Deterministic shadow-replay evaluation outcome for one IncidentClip."""

    clip_id: str
    label: str
    passed: bool
    actions_ok: bool = True
    states_ok: bool = True
    expected_states: List[str] = field(default_factory=list)
    expected_actions: List[str] = field(default_factory=list)
    forbidden_fired: List[str] = field(default_factory=list)
    bleed_actions: int = 0
    signal_ratio: float = 1.0
    low_visibility: bool = False
    state_counts: Dict[str, int] = field(default_factory=dict)
    action_counts: Dict[str, int] = field(default_factory=dict)
    jitter_rms: float = 0.0
    reversals: int = 0
    edge_clamps: int = 0
    event_trace: List[Dict[str, Any]] = field(default_factory=list)
    features: Dict[str, Any] = field(default_factory=dict)
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.clip_id,
            "clip_id": self.clip_id,
            "label": self.label,
            "passed": bool(self.passed),
            "actions_ok": bool(self.actions_ok),
            "states_ok": bool(self.states_ok),
            "expected_states": list(self.expected_states),
            "expected_actions": list(self.expected_actions),
            "forbidden_fired": list(self.forbidden_fired),
            "bleed_actions": int(self.bleed_actions),
            "signal_ratio": round(float(self.signal_ratio), 3),
            "low_visibility": bool(self.low_visibility),
            "state_counts": dict(self.state_counts),
            "action_counts": dict(self.action_counts),
            "jitter_rms": round(float(self.jitter_rms), 5),
            "reversals": int(self.reversals),
            "edge_clamps": int(self.edge_clamps),
            "event_trace": list(self.event_trace[:40]),
            "features": dict(self.features),
            "extra": dict(self.extra),
        }

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)


@dataclass(frozen=True)
class PatchBounds:
    """Safe numeric bounds, immutable safety keys, and cross-parameter invariants."""

    numeric_bounds: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    immutable_keys: FrozenSet[str] = field(default_factory=frozenset)
    invariants: Tuple[Callable[[Dict[str, Any]], Dict[str, Any]], ...] = ()


@dataclass(frozen=True)
class AnomalyRule:
    """Extensible passive KPI anomaly check registered on a BlackBoxRing."""

    name: str
    predicate: Callable[[Dict[str, Any], Sequence[FrameRecord]], bool]
    description: str = ""


@runtime_checkable
class BlackBoxAdapter(Protocol):
    """Schema-agnostic adapter protocol for plugging any perception/control stack into awblackbox."""

    name: str

    def capture_frame(
        self,
        raw_input: Any,
        output: Any = None,
        *,
        t_mono: Optional[float] = None,
        ts: Optional[float] = None,
    ) -> FrameRecord:
        """Convert live callback input/output into a zero-media FrameRecord."""
        ...

    def replay_clip(
        self,
        clip: IncidentClip,
        config: Dict[str, Any],
    ) -> ClipEvalResult:
        """Deterministically replay a frozen IncidentClip under candidate `config`."""
        ...

    def compute_kpis(
        self,
        frames: Sequence[FrameRecord],
        pointer_points: Sequence[Tuple[float, float, float, str]],
        undo_events: Sequence[Tuple[float, str, str]],
        *,
        window_s: float = 15.0,
    ) -> Dict[str, Any]:
        """Compute domain-specific KPIs and optional `anomalies: list[str]`."""
        ...

    def patch_bounds(self) -> PatchBounds:
        """Return safe tunable numeric bounds and immutable safety keys."""
        ...

    def default_config(self) -> Dict[str, Any]:
        """Return default tunable configuration dictionary for this domain."""
        ...

    def diagnose_finding(
        self,
        clip: IncidentClip,
        eval_result: ClipEvalResult,
        config: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """Return domain-specific root-cause findings and optional candidate patches."""
        ...


# ---------------------------------------------------------------------------
# Jitter Helper (proven 2nd-difference RMS formula)
# ---------------------------------------------------------------------------


def compute_pointer_jitter(
    points: Sequence[Tuple[float, float, float, str]],
) -> Dict[str, Any]:
    """Compute 2nd-difference RMS jitter, reversals/s, and edge clamps over `(t, x, y, state)`."""
    if not points:
        return {
            "jitter_rms": 0.0,
            "reversals": 0,
            "reversals_per_s": 0.0,
            "edge_clamps": 0,
            "samples": 0,
        }
    acc_sq: List[float] = []
    reversals = 0
    edge_clamps = 0
    prev_dx = 0.0
    prev_dy = 0.0
    for idx, pt in enumerate(points):
        nx, ny = float(pt[1]), float(pt[2])
        if nx <= 0.001 or nx >= 0.999 or ny <= 0.001 or ny >= 0.999:
            edge_clamps += 1
        if idx == 0:
            continue
        dt = max(1e-3, float(pt[0]) - float(points[idx - 1][0]))
        if dt > 0.25:
            prev_dx = prev_dy = 0.0
            continue
        dx = nx - float(points[idx - 1][1])
        dy = ny - float(points[idx - 1][2])
        step = math.hypot(dx, dy)
        if 0.0005 < step < 0.14:
            if prev_dx != 0.0 or prev_dy != 0.0:
                ddx = dx - prev_dx
                ddy = dy - prev_dy
                acc_sq.append(ddx * ddx + ddy * ddy)
                if (dx * prev_dx < -1e-6) or (dy * prev_dy < -1e-6):
                    reversals += 1
        prev_dx, prev_dy = dx, dy

    jitter_rms = round(math.sqrt(sum(acc_sq) / len(acc_sq)), 5) if acc_sq else 0.0
    span = max(0.5, float(points[-1][0]) - float(points[0][0])) if len(points) >= 2 else 1.0
    rev_per_s = round(reversals / span, 2) if reversals else 0.0
    return {
        "jitter_rms": jitter_rms,
        "reversals": reversals,
        "reversals_per_s": rev_per_s,
        "edge_clamps": edge_clamps,
        "samples": len(points),
    }


# ---------------------------------------------------------------------------
# Generic Built-In Adapter
# ---------------------------------------------------------------------------


class GenericAdapter:
    """Schema-agnostic default BlackBoxAdapter for any perception/control pipeline."""

    name: str = "generic"

    def __init__(
        self,
        *,
        name: str = "generic",
        replay_fn: Optional[Callable[[Dict[str, Any], Dict[str, Any]], Dict[str, Any]]] = None,
        bounds: Optional[PatchBounds] = None,
        defaults: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.name = str(name or "generic")
        self._replay_fn = replay_fn
        self._bounds = bounds or PatchBounds(
            numeric_bounds={
                "trigger_threshold": (0.10, 0.99),
                "safety_threshold": (0.05, 0.99),
                "refractory_s": (0.0, 2.0),
                "min_confirm_frames": (1.0, 15.0),
                "smoothing_alpha": (0.05, 1.0),
                "deadzone": (0.0, 0.10),
            },
            immutable_keys=frozenset(
                {
                    "safety_guard",
                    "privacy_zero_video",
                    "privacy_zero_audio",
                    "allow_raw_media",
                }
            ),
        )
        self._defaults: Dict[str, Any] = dict(
            defaults
            if defaults is not None
            else {
                "safety_guard": True,
                "trigger_threshold": 0.55,
                "safety_threshold": 0.65,
                "refractory_s": 0.0,
                "min_confirm_frames": 1,
                "smoothing_alpha": 1.0,
                "deadzone": 0.0,
            }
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
        t_m = float(t_mono) if t_mono is not None else time.monotonic()
        wall = float(ts) if ts is not None else round(time.time(), 3)

        in_dict = raw_input if isinstance(raw_input, dict) else {"input": raw_input}
        out_dict = output if isinstance(output, dict) else ({} if output is None else {"output": output})

        state = str(
            out_dict.get("state")
            or out_dict.get("pose")
            or in_dict.get("state")
            or in_dict.get("pose")
            or "active"
        )
        actions: List[str] = []
        events: List[Dict[str, Any]] = []
        pointer: Optional[Tuple[float, float]] = None

        raw_actions = out_dict.get("actions") or in_dict.get("actions") or []
        if isinstance(raw_actions, (list, tuple)):
            actions.extend(str(a) for a in raw_actions if a)
        elif isinstance(raw_actions, str) and raw_actions:
            actions.append(raw_actions)

        raw_events = out_dict.get("events") or in_dict.get("events") or []
        if isinstance(raw_events, (list, tuple)):
            for ev in raw_events:
                if isinstance(ev, dict):
                    events.append(ev)
                    act = str(ev.get("action") or "")
                    if act and act not in actions:
                        actions.append(act)
                    if pointer is None and ev.get("nx") is not None and ev.get("ny") is not None:
                        pointer = (float(ev["nx"]), float(ev["ny"]))

        ptr_raw = out_dict.get("pointer") or in_dict.get("pointer")
        if pointer is None and isinstance(ptr_raw, (list, tuple)) and len(ptr_raw) >= 2:
            pointer = (float(ptr_raw[0]), float(ptr_raw[1]))
        elif pointer is None and out_dict.get("nx") is not None and out_dict.get("ny") is not None:
            pointer = (float(out_dict["nx"]), float(out_dict["ny"]))

        metrics: Dict[str, float] = {}
        for src in (in_dict.get("metrics"), out_dict.get("metrics")):
            if isinstance(src, dict):
                for k, v in src.items():
                    if not isinstance(v, bool):
                        try:
                            fv = float(v)
                            if math.isfinite(fv):
                                metrics[str(k)] = fv
                        except (TypeError, ValueError):
                            pass

        flags: Dict[str, bool] = {}
        for src in (in_dict.get("flags"), out_dict.get("flags")):
            if isinstance(src, dict):
                for k, v in src.items():
                    flags[str(k)] = bool(v)
        if "has_subject" not in flags:
            flags["has_subject"] = bool(
                in_dict.get("signals")
                or in_dict.get("landmarks")
                or in_dict.get("hands")
                or out_dict.get("actions")
                or state not in ("none", "empty")
            )

        signals = scrub_media_payload(in_dict.get("signals") if isinstance(in_dict.get("signals"), dict) else in_dict)
        if not isinstance(signals, dict):
            signals = {}
        out_signals = scrub_media_payload(out_dict.get("signals") if isinstance(out_dict.get("signals"), dict) else {})
        if isinstance(out_signals, dict) and out_signals:
            signals.update(out_signals)

        return FrameRecord(
            t_mono=t_m,
            ts=wall,
            state=state,
            signals=signals,
            actions=actions,
            events=events,
            pointer=pointer,
            metrics=metrics,
            flags=flags,
            meta={"adapter": self.name},
        )

    def replay_clip(
        self,
        clip: IncidentClip,
        config: Dict[str, Any],
    ) -> ClipEvalResult:
        cfg = dict(self._defaults)
        cfg.update(dict(config or {}))

        safety_guard = bool(cfg.get("safety_guard", True))
        trigger_threshold = float(cfg.get("trigger_threshold", 0.55))
        safety_threshold = float(cfg.get("safety_threshold", 0.65))
        refractory_s = max(0.0, float(cfg.get("refractory_s", 0.0)))
        min_confirm = max(1, int(round(float(cfg.get("min_confirm_frames", 1)))))
        smoothing_alpha = max(0.05, min(1.0, float(cfg.get("smoothing_alpha", 1.0))))
        deadzone = max(0.0, float(cfg.get("deadzone", 0.0)))

        state_counts: Dict[str, int] = {}
        action_counts: Dict[str, int] = {}
        event_trace: List[Dict[str, Any]] = []
        ptr_pts: List[Tuple[float, float, float, str]] = []
        last_action_at: Dict[str, float] = {}
        confirm_streaks: Dict[str, int] = {}
        smooth_pt: Optional[Tuple[float, float]] = None

        total_frames = 0
        active_frames = 0

        for idx, fr in enumerate(clip.frames):
            if not isinstance(fr, dict):
                continue
            total_frames += 1
            rel_t = float(fr.get("t", idx * (1.0 / 30.0)))
            signals = fr.get("signals") if isinstance(fr.get("signals"), dict) else {}
            metrics = fr.get("metrics") if isinstance(fr.get("metrics"), dict) else {}
            flags = fr.get("flags") if isinstance(fr.get("flags"), dict) else {}

            has_sig = bool(
                flags.get("has_subject", True)
                and (signals or metrics or fr.get("actions") or fr.get("pointer"))
            )
            if has_sig:
                active_frames += 1

            if self._replay_fn is not None:
                step = self._replay_fn(fr, cfg) or {}
                state = str(step.get("state") or fr.get("state") or "idle")
                emitted = [str(a) for a in (step.get("actions") or []) if a]
                ptr_val = step.get("pointer", fr.get("pointer"))
            else:
                state = str(fr.get("state") or "idle")
                emitted = []
                ptr_val = fr.get("pointer")

                safety_score = signals.get("safety_score", metrics.get("safety_score"))
                safety_triggered = bool(
                    safety_guard
                    and (
                        flags.get("safety_paused")
                        or flags.get("face_touch")
                        or flags.get("estop")
                        or (safety_score is not None and float(safety_score) >= safety_threshold)
                    )
                )
                if safety_triggered:
                    state = str(signals.get("safety_state") or "safety_paused")
                    confirm_streaks.clear()
                else:
                    candidates = signals.get("candidates")
                    if isinstance(candidates, list):
                        fired_this_frame: set[str] = set()
                        for cand in candidates:
                            if not isinstance(cand, dict):
                                continue
                            act = str(cand.get("action") or "")
                            score = float(cand.get("score", 0.0))
                            if act and score >= trigger_threshold:
                                fired_this_frame.add(act)
                                confirm_streaks[act] = confirm_streaks.get(act, 0) + 1
                                if confirm_streaks[act] >= min_confirm:
                                    prev_t = last_action_at.get(act, -1e9)
                                    if (rel_t - prev_t) >= refractory_s:
                                        emitted.append(act)
                                        last_action_at[act] = rel_t
                                        if cand.get("state"):
                                            state = str(cand["state"])
                        for k in list(confirm_streaks.keys()):
                            if k not in fired_this_frame:
                                confirm_streaks[k] = 0
                    elif "action" in signals and "score" in signals:
                        act = str(signals.get("action") or "")
                        score = float(signals.get("score", 0.0))
                        if act and score >= trigger_threshold:
                            confirm_streaks[act] = confirm_streaks.get(act, 0) + 1
                            if confirm_streaks[act] >= min_confirm:
                                prev_t = last_action_at.get(act, -1e9)
                                if (rel_t - prev_t) >= refractory_s:
                                    emitted.append(act)
                                    last_action_at[act] = rel_t
                        elif act:
                            confirm_streaks[act] = 0
                    else:
                        # Passthrough recorded actions (respecting refractory if configured)
                        for raw_a in fr.get("actions") or []:
                            act = str(raw_a or "")
                            if not act:
                                continue
                            prev_t = last_action_at.get(act, -1e9)
                            if act in _CONTINUOUS_ACTIONS or (rel_t - prev_t) >= refractory_s:
                                emitted.append(act)
                                last_action_at[act] = rel_t

            state_counts[state] = state_counts.get(state, 0) + 1
            for act in emitted:
                action_counts[act] = action_counts.get(act, 0) + 1
                if act not in _CONTINUOUS_ACTIONS:
                    event_trace.append({"t": round(rel_t, 3), "state": state, "action": act})

            if isinstance(ptr_val, (list, tuple)) and len(ptr_val) >= 2:
                rx, ry = float(ptr_val[0]), float(ptr_val[1])
                if smooth_pt is None:
                    smooth_pt = (rx, ry)
                else:
                    dist = math.hypot(rx - smooth_pt[0], ry - smooth_pt[1])
                    if dist >= deadzone:
                        sx = smooth_pt[0] + smoothing_alpha * (rx - smooth_pt[0])
                        sy = smooth_pt[1] + smoothing_alpha * (ry - smooth_pt[1])
                        smooth_pt = (sx, sy)
                ptr_pts.append((rel_t, smooth_pt[0], smooth_pt[1], state))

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
        bleed_actions = sum(
            int(v)
            for k, v in action_counts.items()
            if k not in exp_set and k not in _CONTINUOUS_ACTIONS
        )
        signal_ratio = round(active_frames / max(1, total_frames), 3)
        low_visibility = bool(exp_actions and signal_ratio < 0.30)
        passed = bool(actions_ok and states_ok and not forbidden_fired)

        pstats = compute_pointer_jitter(ptr_pts)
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
            jitter_rms=float(pstats["jitter_rms"]),
            reversals=int(pstats["reversals"]),
            edge_clamps=int(pstats["edge_clamps"]),
            event_trace=event_trace[:40],
        )

    def compute_kpis(
        self,
        frames: Sequence[FrameRecord],
        pointer_points: Sequence[Tuple[float, float, float, str]],
        undo_events: Sequence[Tuple[float, str, str]],
        *,
        window_s: float = 15.0,
    ) -> Dict[str, Any]:
        del frames, pointer_points, undo_events, window_s
        return {}

    def diagnose_finding(
        self,
        clip: IncidentClip,
        eval_result: ClipEvalResult,
        config: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        findings: List[Dict[str, Any]] = []
        if not eval_result.passed and eval_result.forbidden_fired:
            cur_thr = float(config.get("trigger_threshold", 0.55))
            cur_safe = float(config.get("safety_threshold", 0.65))
            findings.append(
                {
                    "category": "forbidden_action_leak",
                    "severity": "high",
                    "clip_id": clip.id,
                    "label": clip.label,
                    "summary": (
                        f"Clip '{clip.id}' fired forbidden actions {eval_result.forbidden_fired}; "
                        "tighten trigger/safety thresholds."
                    ),
                    "evidence": {"forbidden_fired": eval_result.forbidden_fired},
                    "candidate_bundles": [
                        {
                            "name": "tighten_trigger_threshold",
                            "overrides": {
                                "trigger_threshold": round(min(0.95, cur_thr + 0.15), 3),
                                "safety_threshold": round(max(0.20, cur_safe - 0.15), 3),
                            },
                        },
                    ],
                }
            )
        elif not eval_result.passed and not eval_result.actions_ok and not eval_result.low_visibility:
            cur_thr = float(config.get("trigger_threshold", 0.55))
            findings.append(
                {
                    "category": "missed_expected_action",
                    "severity": "medium",
                    "clip_id": clip.id,
                    "label": clip.label,
                    "summary": (
                        f"Clip '{clip.id}' missed expected actions {eval_result.expected_actions}."
                    ),
                    "evidence": {"action_counts": eval_result.action_counts},
                    "candidate_bundles": [
                        {
                            "name": "lower_trigger_threshold",
                            "overrides": {
                                "trigger_threshold": round(max(0.15, cur_thr - 0.15), 3),
                            },
                        },
                    ],
                }
            )
        return findings


# ---------------------------------------------------------------------------
# Bounded RAM Ring Buffers
# ---------------------------------------------------------------------------


class PointerRing:
    """Bounded RAM ring of `(t_mono, x, y, state)` continuous trajectory samples."""

    def __init__(self, maxlen: int = 240) -> None:
        self._maxlen = max(1, int(maxlen))
        self._lock = threading.RLock()
        self._buf: Deque[Tuple[float, float, float, str]] = collections.deque(maxlen=self._maxlen)

    @property
    def maxlen(self) -> int:
        return self._maxlen

    def __len__(self) -> int:
        with self._lock:
            return len(self._buf)

    def clear(self) -> None:
        with self._lock:
            self._buf.clear()

    def append(
        self,
        x: float,
        y: float,
        *,
        state: str = "",
        t_mono: Optional[float] = None,
    ) -> None:
        fx, fy = float(x), float(y)
        if not (math.isfinite(fx) and math.isfinite(fy)):
            return
        t_m = float(t_mono) if t_mono is not None else time.monotonic()
        with self._lock:
            self._buf.append((t_m, fx, fy, str(state or "")))

    def snapshot(self) -> List[Tuple[float, float, float, str]]:
        with self._lock:
            return list(self._buf)

    def window(
        self,
        window_s: float = 15.0,
        *,
        now_m: Optional[float] = None,
    ) -> List[Tuple[float, float, float, str]]:
        pts = self.snapshot()
        if not pts:
            return []
        t_end = float(now_m) if now_m is not None else float(pts[-1][0])
        t_cut = t_end - max(0.5, float(window_s))
        return [p for p in pts if p[0] >= t_cut]

    def compute_jitter(
        self,
        window_s: float = 15.0,
        *,
        now_m: Optional[float] = None,
    ) -> Dict[str, Any]:
        return compute_pointer_jitter(self.window(window_s=window_s, now_m=now_m))


class UndoRing:
    """Bounded RAM ring correlating negative user signals (`Esc`/`Ctrl+Z`/cancel) with recent actions."""

    def __init__(self, maxlen: int = 64) -> None:
        self._maxlen = max(1, int(maxlen))
        self._lock = threading.RLock()
        self._buf: Deque[Tuple[float, str, str]] = collections.deque(maxlen=self._maxlen)
        self._last_action_at: float = 0.0
        self._last_action_name: str = ""

    @property
    def maxlen(self) -> int:
        return self._maxlen

    def __len__(self) -> int:
        with self._lock:
            return len(self._buf)

    def clear(self) -> None:
        with self._lock:
            self._buf.clear()
            self._last_action_at = 0.0
            self._last_action_name = ""

    def mark_action(self, action_name: str, *, t_mono: Optional[float] = None) -> None:
        name = str(action_name or "").strip()
        if not name or name in _CONTINUOUS_ACTIONS:
            return
        t_m = float(t_mono) if t_mono is not None else time.monotonic()
        with self._lock:
            self._last_action_at = t_m
            self._last_action_name = name

    def record_undo(
        self,
        signal: str = "undo",
        *,
        window_s: float = 3.0,
        t_mono: Optional[float] = None,
    ) -> Dict[str, Any]:
        t_m = float(t_mono) if t_mono is not None else time.monotonic()
        with self._lock:
            dt = t_m - self._last_action_at
            correlated = bool(
                self._last_action_name and 0.0 <= dt <= max(0.5, float(window_s))
            )
            action = self._last_action_name if correlated else ""
            if correlated:
                self._buf.append((t_m, str(signal or "undo")[:32], action))
            return {
                "ok": True,
                "correlated": correlated,
                "action": action,
                "dt_s": round(dt, 3) if correlated else None,
            }

    def snapshot(self) -> List[Tuple[float, str, str]]:
        with self._lock:
            return list(self._buf)

    def recent(
        self,
        window_s: float = 15.0,
        *,
        now_m: Optional[float] = None,
    ) -> List[Tuple[float, str, str]]:
        items = self.snapshot()
        if not items:
            return []
        t_end = float(now_m) if now_m is not None else float(items[-1][0])
        t_cut = t_end - max(0.5, float(window_s))
        return [u for u in items if u[0] >= t_cut]


class BlackBoxRing:
    """Bounded zero-video RAM flight-recorder ring with extensible KPI + passive anomaly engine."""

    def __init__(
        self,
        maxlen: int = 900,
        *,
        pointer_maxlen: int = 240,
        undo_maxlen: int = 64,
        adapter: Optional[BlackBoxAdapter] = None,
        anomaly_rules: Optional[Sequence[AnomalyRule]] = None,
    ) -> None:
        self._maxlen = max(1, int(maxlen))
        self._lock = threading.RLock()
        self._frames: Deque[FrameRecord] = collections.deque(maxlen=self._maxlen)
        self.pointer_ring = PointerRing(maxlen=pointer_maxlen)
        self.undo_ring = UndoRing(maxlen=undo_maxlen)
        self.adapter: BlackBoxAdapter = adapter if adapter is not None else GenericAdapter()
        self._anomaly_rules: List[AnomalyRule] = list(anomaly_rules or ())

    @property
    def maxlen(self) -> int:
        return self._maxlen

    def __len__(self) -> int:
        with self._lock:
            return len(self._frames)

    def clear(self) -> None:
        with self._lock:
            self._frames.clear()
        self.pointer_ring.clear()
        self.undo_ring.clear()

    def add_anomaly_rule(self, rule: AnomalyRule) -> None:
        with self._lock:
            self._anomaly_rules.append(rule)

    def snapshot(self) -> List[FrameRecord]:
        with self._lock:
            return list(self._frames)

    def push(self, frame: FrameRecord) -> FrameRecord:
        """Append a scrubbed FrameRecord and update pointer/undo side-rings."""
        if not isinstance(frame, FrameRecord):
            frame = FrameRecord.from_dict(frame)  # type: ignore[arg-type]
        with self._lock:
            self._frames.append(frame)
        if frame.pointer is not None:
            self.pointer_ring.append(
                frame.pointer[0],
                frame.pointer[1],
                state=frame.state,
                t_mono=frame.t_mono,
            )
        for act in frame.actions:
            if act not in _CONTINUOUS_ACTIONS:
                self.undo_ring.mark_action(act, t_mono=frame.t_mono)
        return frame

    def record(
        self,
        raw_input: Any = None,
        output: Any = None,
        *,
        t_mono: Optional[float] = None,
        ts: Optional[float] = None,
        adapter: Optional[BlackBoxAdapter] = None,
    ) -> FrameRecord:
        """Capture one frame through the configured adapter (scrubbing all raw media) and push."""
        adp = adapter if adapter is not None else self.adapter
        fr = adp.capture_frame(raw_input, output, t_mono=t_mono, ts=ts)
        return self.push(fr)

    def record_undo(
        self,
        signal: str = "undo",
        *,
        window_s: float = 3.0,
        t_mono: Optional[float] = None,
    ) -> Dict[str, Any]:
        return self.undo_ring.record_undo(signal=signal, window_s=window_s, t_mono=t_mono)

    def health_kpis(self, window_s: float = 15.0) -> Dict[str, Any]:
        """Compute rolling passive perception health KPIs and active anomaly codes."""
        frames = self.snapshot()
        if not frames:
            return {
                "ok": True,
                "adapter": getattr(self.adapter, "name", "generic"),
                "flight_ring_frames": 0,
                "flight_ring_span_s": 0.0,
                "window_frames": 0,
                "active_frames": 0,
                "fps": 0.0,
                "jitter_rms": 0.0,
                "reversals_per_s": 0.0,
                "edge_clamps": 0,
                "unknown_rate": 0.0,
                "stuck_standby_rate": 0.0,
                "safety_pause_rate": 0.0,
                "undo_after_action_count": 0,
                "anomalies": [],
            }

        t_end = float(frames[-1].t_mono)
        win = max(1.0, float(window_s))
        t_cut = t_end - win
        sub = [f for f in frames if f.t_mono >= t_cut] or frames
        span_s = max(0.0, float(sub[-1].t_mono) - float(sub[0].t_mono))
        n = len(sub)
        fps = round((n - 1) / span_s, 1) if n >= 2 and span_s > 0.05 else 0.0

        active_frames = sum(
            1
            for f in sub
            if f.flags.get("has_subject", True)
            and (f.signals or f.metrics or f.actions or f.state not in ("none", "empty"))
        )
        unk_n = sum(1 for f in sub if f.state == "unknown")
        stuck_n = sum(
            1
            for f in sub
            if f.flags.get("stuck_standby")
            or (
                f.flags.get("has_subject", bool(f.signals))
                and f.state in ("standby", "resting")
                and bool(f.signals)
            )
        )
        safety_n = sum(
            1
            for f in sub
            if f.flags.get("safety_paused")
            or f.flags.get("face_touch")
            or f.flags.get("estop")
            or f.state in ("face_touch", "safety_paused", "estop")
        )

        p_sub = self.pointer_ring.window(window_s=win, now_m=t_end)
        pstats = compute_pointer_jitter(p_sub)
        jitter_rms = float(pstats["jitter_rms"])
        rev_per_s = float(pstats["reversals_per_s"])
        edge_clamps = int(pstats["edge_clamps"])

        undo_sub = self.undo_ring.recent(window_s=win, now_m=t_end)
        undo_count = len(undo_sub)

        unk_rate = round(unk_n / max(1, active_frames), 3) if active_frames else 0.0
        stuck_rate = round(stuck_n / max(1, active_frames), 3) if active_frames else 0.0
        safety_rate = round(safety_n / max(1, n), 3)

        anomalies: List[str] = []
        if jitter_rms >= 0.012 or rev_per_s >= 7.0:
            anomalies.append("high_jitter")
        if active_frames >= 10 and stuck_rate >= 0.60:
            anomalies.append("stuck_standby")
        if active_frames >= 10 and unk_rate >= 0.45:
            anomalies.append("high_unknown_rate")
        if undo_count >= 3:
            anomalies.append("high_undo_after_action")

        kpis: Dict[str, Any] = {
            "ok": True,
            "adapter": getattr(self.adapter, "name", "generic"),
            "flight_ring_frames": len(frames),
            "flight_ring_span_s": round(span_s, 2),
            "window_frames": n,
            "active_frames": active_frames,
            "fps": fps,
            "jitter_rms": jitter_rms,
            "reversals_per_s": rev_per_s,
            "edge_clamps": edge_clamps,
            "unknown_rate": unk_rate,
            "stuck_standby_rate": stuck_rate,
            "safety_pause_rate": safety_rate,
            "undo_after_action_count": undo_count,
            "anomalies": anomalies,
        }

        # Merge domain-specific KPIs & custom anomalies from the adapter
        adapter_kpis = self.adapter.compute_kpis(sub, p_sub, undo_sub, window_s=win)
        if isinstance(adapter_kpis, dict):
            extra_anoms = adapter_kpis.get("anomalies")
            for k, v in adapter_kpis.items():
                if k == "anomalies":
                    continue
                kpis[k] = v
            if isinstance(extra_anoms, (list, tuple)):
                for code in extra_anoms:
                    c = str(code or "").strip()
                    if c and c not in anomalies:
                        anomalies.append(c)

        # Evaluate user-registered custom AnomalyRules
        with self._lock:
            rules = list(self._anomaly_rules)
        for rule in rules:
            try:
                if rule.predicate(kpis, sub) and rule.name not in anomalies:
                    anomalies.append(rule.name)
            except Exception:
                continue

        kpis["anomalies"] = anomalies
        return kpis

    def capture_incident(
        self,
        kind: str = "false_positive",
        *,
        expected_label: str = "",
        window_s: float = 10.0,
        notes: str = "",
        expected_states: Optional[Sequence[str]] = None,
        expected_actions: Optional[Sequence[str]] = None,
        forbidden_actions: Optional[Sequence[str]] = None,
        active_config: Optional[Dict[str, Any]] = None,
        save: bool = False,
        library_dir: Optional[Path] = None,
        sign_key: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Freeze the last `window_s` seconds of scrubbed telemetry into an `IncidentClip`."""
        frames = self.snapshot()
        if not frames:
            return {
                "ok": False,
                "error": "flight recorder ring is empty — record telemetry frames before capturing",
            }

        k = str(kind or "false_positive").strip().lower()
        if k not in ("false_positive", "missed", "jitter", "safety", "face_touch", "custom"):
            k = "false_positive"
        exp_lbl = str(expected_label or "").strip().lower()

        t_end = float(frames[-1].t_mono)
        win = max(0.5, min(60.0, float(window_s)))
        t_cut = t_end - win
        sliced = [f for f in frames if f.t_mono >= t_cut] or frames[-min(len(frames), 90) :]
        t0 = float(sliced[0].t_mono)

        obs_states: Dict[str, int] = {}
        obs_actions: Dict[str, int] = {}
        serialized_frames: List[Dict[str, Any]] = []
        for fr in sliced:
            obs_states[fr.state] = obs_states.get(fr.state, 0) + 1
            for act in fr.actions:
                obs_actions[act] = obs_actions.get(act, 0) + 1
            serialized_frames.append(fr.to_dict(t0=t0))

        duration_s = round(max(0.0, float(sliced[-1].t_mono) - t0), 2)
        fps = round((len(sliced) - 1) / duration_s, 1) if len(sliced) >= 2 and duration_s > 0.05 else 0.0

        is_negative = k in ("false_positive", "safety", "face_touch")
        label = exp_lbl or (f"incident_{k}" if k != "face_touch" else "face_touch")
        if forbidden_actions is not None:
            forb = [str(a) for a in forbidden_actions]
        elif is_negative:
            forb = sorted(a for a in obs_actions.keys() if a not in _CONTINUOUS_ACTIONS)
        else:
            forb = []

        ts_tag = time.strftime("%Y%m%dT%H%M%S", time.localtime())
        clip_id = f"{ts_tag}_inc_{sanitize_slug(k)}_{sanitize_slug(label)}"
        clip = IncidentClip(
            id=clip_id,
            label=label,
            incident_kind=k,
            adapter=getattr(self.adapter, "name", "generic"),
            title=f"Incident ({k}): {label}",
            negative=is_negative,
            expected_label=exp_lbl,
            notes=str(notes or ""),
            duration_s=duration_s,
            fps_measured=fps,
            expected_states=list(expected_states or []),
            expected_actions=list(expected_actions or []),
            forbidden_actions=forb,
            observed_states=obs_states,
            observed_actions=obs_actions,
            config_snapshot=dict(active_config or {}),
            frames=serialized_frames,
        )

        saved_path = ""
        receipt_dict: Optional[Dict[str, Any]] = None
        if save:
            from .replay import IncidentLibrary

            lib = IncidentLibrary(library_dir)
            saved_path = str(lib.save_clip(clip))
        if sign_key is not None or save:
            from .receipts import create_receipt

            receipt = create_receipt(
                clip.to_dict(),
                subject_kind="incident_clip",
                subject_id=clip.id,
                adapter=clip.adapter,
                key_path=sign_key,
            )
            receipt_dict = receipt.to_dict()
            if saved_path:
                rcpt_path = Path(saved_path).with_suffix(".receipt.json")
                from .receipts import write_receipt

                write_receipt(receipt, rcpt_path)

        return {
            "ok": True,
            "id": clip.id,
            "label": clip.label,
            "incident_kind": clip.incident_kind,
            "adapter": clip.adapter,
            "saved": bool(save),
            "path": saved_path,
            "frames": len(serialized_frames),
            "duration_s": duration_s,
            "observed_states": obs_states,
            "observed_actions": obs_actions,
            "clip": clip.to_dict(),
            "receipt": receipt_dict,
        }

    def watch(
        self,
        fn: Optional[Callable[..., Any]] = None,
        *,
        adapter: Optional[BlackBoxAdapter] = None,
        input_extractor: Optional[Callable[..., Any]] = None,
        output_extractor: Optional[Callable[[Any], Any]] = None,
    ) -> Callable[..., Any]:
        """3-line decorator wrapping any sync or async perception/control callback.

        Usage::

            @blackbox.watch
            def on_frame(landmarks):
                return {"state": "point", "actions": ["pointer.move"], "pointer": (0.5, 0.5)}
        """
        adp = adapter if adapter is not None else self.adapter

        def _extract_input(args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
            if input_extractor is not None:
                return input_extractor(*args, **kwargs)
            if len(args) == 1 and not kwargs:
                return args[0]
            if not args and kwargs:
                return dict(kwargs)
            return {"args": list(args), "kwargs": dict(kwargs)}

        def _record_safe(args: Tuple[Any, ...], kwargs: Dict[str, Any], result: Any) -> None:
            try:
                raw_in = _extract_input(args, kwargs)
                raw_out = output_extractor(result) if output_extractor is not None else result
                self.record(raw_in, raw_out, adapter=adp)
            except Exception:
                # Telemetry capture must never crash a real-time control loop
                pass

        def _decorate(target: Callable[..., Any]) -> Callable[..., Any]:
            if inspect.iscoroutinefunction(target):

                @functools.wraps(target)
                async def _async_wrapper(*args: Any, **kwargs: Any) -> Any:
                    res = await target(*args, **kwargs)
                    _record_safe(args, kwargs, res)
                    return res

                setattr(_async_wrapper, "blackbox_ring", self)
                return _async_wrapper

            @functools.wraps(target)
            def _sync_wrapper(*args: Any, **kwargs: Any) -> Any:
                res = target(*args, **kwargs)
                _record_safe(args, kwargs, res)
                return res

            setattr(_sync_wrapper, "blackbox_ring", self)
            return _sync_wrapper

        if fn is not None and callable(fn):
            return _decorate(fn)
        return _decorate


class BlackBox:
    """High-level entry point combining bounded RAM rings, adapter, and `@blackbox.watch`."""

    def __init__(
        self,
        *,
        maxlen: int = 900,
        pointer_maxlen: int = 240,
        undo_maxlen: int = 64,
        adapter: Optional[BlackBoxAdapter] = None,
        anomaly_rules: Optional[Sequence[AnomalyRule]] = None,
    ) -> None:
        self.ring = BlackBoxRing(
            maxlen=maxlen,
            pointer_maxlen=pointer_maxlen,
            undo_maxlen=undo_maxlen,
            adapter=adapter,
            anomaly_rules=anomaly_rules,
        )

    @property
    def adapter(self) -> BlackBoxAdapter:
        return self.ring.adapter

    def watch(
        self,
        fn: Optional[Callable[..., Any]] = None,
        *,
        adapter: Optional[BlackBoxAdapter] = None,
        input_extractor: Optional[Callable[..., Any]] = None,
        output_extractor: Optional[Callable[[Any], Any]] = None,
    ) -> Callable[..., Any]:
        return self.ring.watch(
            fn,
            adapter=adapter,
            input_extractor=input_extractor,
            output_extractor=output_extractor,
        )

    def record(self, raw_input: Any = None, output: Any = None, **kwargs: Any) -> FrameRecord:
        return self.ring.record(raw_input, output, **kwargs)

    def record_undo(self, signal: str = "undo", **kwargs: Any) -> Dict[str, Any]:
        return self.ring.record_undo(signal, **kwargs)

    def health_kpis(self, window_s: float = 15.0) -> Dict[str, Any]:
        return self.ring.health_kpis(window_s=window_s)

    def capture_incident(self, kind: str = "false_positive", **kwargs: Any) -> Dict[str, Any]:
        return self.ring.capture_incident(kind=kind, **kwargs)


_DEFAULT_BLACKBOX = BlackBox()


def get_default_blackbox() -> BlackBox:
    """Return the process-wide default BlackBox instance used by `@awblackbox.watch`."""
    return _DEFAULT_BLACKBOX


def watch(
    fn: Optional[Callable[..., Any]] = None,
    *,
    adapter: Optional[BlackBoxAdapter] = None,
    ring: Optional[BlackBoxRing] = None,
    input_extractor: Optional[Callable[..., Any]] = None,
    output_extractor: Optional[Callable[[Any], Any]] = None,
) -> Callable[..., Any]:
    """Module-level 3-line decorator (`@awblackbox.watch`) backed by the default ring."""
    target_ring = ring if ring is not None else _DEFAULT_BLACKBOX.ring
    return target_ring.watch(
        fn,
        adapter=adapter,
        input_extractor=input_extractor,
        output_extractor=output_extractor,
    )
