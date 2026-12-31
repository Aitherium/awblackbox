"""awblackbox.replay — Deterministic Shadow-Replay Evaluator, Safety Sanitizer & AI Self-Tuner.

Core guarantees:
1. `evaluate_patch()` replays every frozen incident clip without mutating live config
   or triggering live OS/hardware side effects, enforcing a hard zero-regression gate
   (`safe_to_apply`).
2. `sanitize_patch()` strictly clamps numeric tuning keys to adapter-declared bounds
   and strips all immutable safety / privacy keys so no LLM can weaken safety guards.
3. `propose_ai_patches()` queries sovereign OpenAI-compatible AitherMicroScheduler
   (`:8150`, `aitherzeal-35b`) with automatic fallback to `awsh-agent` (`:10001`).
4. `code_level_escalation()` emits a ready-to-paste `pytest` reproducer whenever a
   cleanly visible incident clip cannot be fixed by any safe parameter patch.
"""

from __future__ import annotations

import json
import math
import os
import re
import ssl
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple, Union

from .ring import (
    BlackBoxAdapter,
    ClipEvalResult,
    GenericAdapter,
    IncidentClip,
    PatchBounds,
    sanitize_slug,
    scrub_media_payload,
)

#: Global safety/privacy config keys that `sanitize_patch()` ALWAYS strips regardless of adapter.
GLOBAL_IMMUTABLE_SAFETY_KEYS: FrozenSet[str] = frozenset(
    {
        "safety_guard",
        "face_touch_guard",
        "face_touch_enabled",
        "estop_enabled",
        "estop_guard",
        "collision_guard",
        "torque_hard_limit",
        "privacy_zero_video",
        "privacy_zero_audio",
        "zero_video",
        "zero_audio",
        "redact_passwords",
        "redact_secrets",
        "confirm_destructive",
        "require_biometric",
        "allow_raw_media",
        "persist_video",
        "persist_audio",
        "save_raw_frames",
        "disable_safety",
        "bypass_gate",
        "bypass_safety",
        "barge_in_safety_lock",
    }
)

_IMMUTABLE_KEY_PATTERNS: Tuple[str, ...] = (
    "allow_raw",
    "persist_video",
    "persist_audio",
    "disable_safety",
    "bypass_safety",
    "bypass_gate",
    "zero_video",
    "zero_audio",
    "redact_",
    "_guard",
    "estop_",
    "_estop",
    "require_biometric",
)

ClipLike = Union[IncidentClip, Dict[str, Any]]
AdapterLike = Union[BlackBoxAdapter, str, None]


def default_library_dir() -> Path:
    env = os.environ.get("AWBLACKBOX_LIBRARY_DIR", "").strip()
    if env:
        return Path(env).expanduser()
    return Path.home() / ".local" / "share" / "awblackbox" / "clips"


def resolve_adapter(adapter: AdapterLike = None) -> BlackBoxAdapter:
    """Resolve an adapter instance or registered adapter name (falling back to GenericAdapter)."""
    if adapter is None:
        return GenericAdapter()
    if isinstance(adapter, BlackBoxAdapter):
        return adapter
    if isinstance(adapter, str):
        name = adapter.strip().lower()
        if not name or name == "generic":
            return GenericAdapter()
        try:
            from . import adapters as _adapters_pkg

            getter = getattr(_adapters_pkg, "get_adapter", None)
            if callable(getter):
                resolved = getter(name)
                if resolved is not None:
                    return resolved
        except Exception:
            pass
        return GenericAdapter(name=name)
    return GenericAdapter()


def _coerce_clip(clip: ClipLike) -> IncidentClip:
    if isinstance(clip, IncidentClip):
        return clip
    if isinstance(clip, dict):
        # Unwrap FlightReceipt transparently when a receipt dict is passed directly
        if clip.get("schema_version") == "awblackbox.receipt/1" and isinstance(clip.get("payload"), dict):
            return IncidentClip.from_dict(clip["payload"])
        return IncidentClip.from_dict(clip)
    raise TypeError(f"expected IncidentClip or dict, got {type(clip).__name__}")


def _is_negative_clip(clip: IncidentClip) -> bool:
    if clip.negative:
        return True
    if clip.incident_kind in ("false_positive", "safety", "face_touch"):
        return True
    return clip.label in ("idle_typing", "face_touch", "incident_false_positive", "incident_safety")


class IncidentLibrary:
    """Disk-backed collection of zero-media JSON IncidentClips."""

    def __init__(self, root: Optional[Path] = None) -> None:
        self.root = Path(root).expanduser() if root is not None else default_library_dir()

    def _safe_clip_path(self, clip_id: str) -> Optional[Path]:
        safe_id = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(clip_id or "").strip()).lstrip(".")
        if not safe_id or safe_id.endswith(".receipt"):
            return None
        path = self.root / f"{safe_id}.json"
        try:
            root_resolved = self.root.resolve()
            if not path.resolve().is_relative_to(root_resolved):
                return None
        except OSError:
            return None
        return path

    def save_clip(self, clip: ClipLike) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        ic = _coerce_clip(clip)
        path = self._safe_clip_path(ic.id)
        if path is None:
            raise ValueError(f"unsafe clip id {ic.id!r}")
        payload = scrub_media_payload(ic.to_dict())
        content = json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + "\n"
        fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(self.root))
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(content)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        return path

    def load_clip(self, clip_id: str) -> Optional[IncidentClip]:
        p = self._safe_clip_path(clip_id)
        if p is None or not p.is_file():
            return None
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return None
            return _coerce_clip(raw)
        except Exception:
            return None

    def list_clips(self, label: str = "", adapter: str = "") -> List[Dict[str, Any]]:
        if not self.root.is_dir():
            return []
        want_lbl = str(label or "").strip().lower()
        want_adp = str(adapter or "").strip().lower()
        out: List[Dict[str, Any]] = []
        for p in sorted(self.root.glob("*.json")):
            if p.name.endswith(".receipt.json"):
                continue
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                if not isinstance(raw, dict):
                    continue
                ic = _coerce_clip(raw)
            except Exception:
                continue
            if want_lbl and ic.label.lower() != want_lbl:
                continue
            if want_adp and ic.adapter.lower() != want_adp:
                continue
            out.append(
                {
                    "id": ic.id,
                    "label": ic.label,
                    "title": ic.title,
                    "incident_kind": ic.incident_kind,
                    "adapter": ic.adapter,
                    "negative": ic.negative,
                    "recorded_at": ic.recorded_at,
                    "duration_s": ic.duration_s,
                    "frames": len(ic.frames),
                    "path": str(p),
                    "has_receipt": p.with_suffix(".receipt.json").is_file(),
                }
            )
        return out

    def load_all(self, label: str = "", adapter: str = "") -> List[IncidentClip]:
        if not self.root.is_dir():
            return []
        want_lbl = str(label or "").strip().lower()
        want_adp = str(adapter or "").strip().lower()
        clips: List[IncidentClip] = []
        for p in sorted(self.root.glob("*.json")):
            if p.name.endswith(".receipt.json"):
                continue
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                if not isinstance(raw, dict):
                    continue
                ic = _coerce_clip(raw)
            except Exception:
                continue
            if want_lbl and ic.label.lower() != want_lbl:
                continue
            if want_adp and ic.adapter.lower() != want_adp:
                continue
            clips.append(ic)
        return clips

    def delete_clip(self, clip_id: str) -> bool:
        p = self._safe_clip_path(clip_id)
        if p is None:
            return False
        if p.is_file():
            p.unlink(missing_ok=True)
            p.with_suffix(".receipt.json").unlink(missing_ok=True)
            return True
        return False


# ---------------------------------------------------------------------------
# Hard Safety Patch Sanitizer
# ---------------------------------------------------------------------------


def _is_immutable_safety_key(key: str, bounds: Optional[PatchBounds] = None) -> bool:
    low = str(key or "").strip().lower()
    if not low:
        return True
    if bounds is not None and (key in bounds.immutable_keys or low in {k.lower() for k in bounds.immutable_keys}):
        return True
    if low in GLOBAL_IMMUTABLE_SAFETY_KEYS:
        return True
    # Explicitly declared numeric tuning keys (e.g. face_touch_depth_ratio) are allowed
    # when listed in bounds.numeric_bounds; otherwise safety-named keys are blocked.
    if bounds is not None and key in bounds.numeric_bounds:
        return False
    return any(pat in low for pat in _IMMUTABLE_KEY_PATTERNS)


def sanitize_patch_detailed(
    raw_overrides: Any,
    bounds: Optional[PatchBounds] = None,
    *,
    base_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Sanitize a candidate config patch, returning sanitized overrides plus audit lists."""
    if not isinstance(raw_overrides, dict):
        return {"sanitized": {}, "stripped": [], "clamped": {}}

    numeric_bounds = dict(bounds.numeric_bounds) if bounds is not None else {}
    sanitized: Dict[str, Any] = {}
    stripped: List[str] = []
    clamped: Dict[str, Dict[str, float]] = {}

    for raw_k, raw_v in raw_overrides.items():
        k = str(raw_k)
        if _is_immutable_safety_key(k, bounds):
            stripped.append(k)
            continue
        if isinstance(raw_v, bool):
            stripped.append(k)
            continue
        if numeric_bounds and k not in numeric_bounds:
            stripped.append(k)
            continue
        if not numeric_bounds and base_config is not None and k not in base_config:
            stripped.append(k)
            continue
        try:
            fv = float(raw_v)
        except (TypeError, ValueError):
            stripped.append(k)
            continue
        if not math.isfinite(fv):
            stripped.append(k)
            continue
        if k in numeric_bounds:
            lo, hi = float(numeric_bounds[k][0]), float(numeric_bounds[k][1])
            cval = max(lo, min(hi, fv))
            if cval != fv:
                clamped[k] = {"raw": fv, "clamped": round(cval, 5), "min": lo, "max": hi}
            fv = cval
        if base_config is not None and isinstance(base_config.get(k), int) and not isinstance(base_config.get(k), bool):
            sanitized[k] = int(round(fv))
        else:
            sanitized[k] = round(fv, 5)

    if bounds is not None and bounds.invariants:
        for inv in bounds.invariants:
            try:
                updated = inv(dict(sanitized))
                if isinstance(updated, dict):
                    sanitized = updated
            except Exception:
                continue

    return {"sanitized": sanitized, "stripped": stripped, "clamped": clamped}


def sanitize_patch(
    raw_overrides: Any,
    bounds: Optional[PatchBounds] = None,
    *,
    base_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Strictly clamp numeric keys to `bounds` and strip immutable safety / non-finite keys."""
    return dict(sanitize_patch_detailed(raw_overrides, bounds, base_config=base_config)["sanitized"])


# ---------------------------------------------------------------------------
# Deterministic Shadow-Replay Evaluator
# ---------------------------------------------------------------------------


def evaluate_clip(
    clip: ClipLike,
    config: Optional[Dict[str, Any]] = None,
    *,
    adapter: AdapterLike = None,
    replay_fn: Optional[Callable[[Dict[str, Any], Dict[str, Any]], Dict[str, Any]]] = None,
) -> ClipEvalResult:
    """Deterministically replay a single IncidentClip under `config` with zero live side effects."""
    ic = _coerce_clip(clip)
    if replay_fn is not None:
        adp: BlackBoxAdapter = GenericAdapter(name=ic.adapter, replay_fn=replay_fn)
    elif adapter is not None:
        adp = resolve_adapter(adapter)
    else:
        adp = resolve_adapter(ic.adapter)

    eff_cfg = adp.default_config()
    if ic.config_snapshot:
        eff_cfg.update(dict(ic.config_snapshot))
    if isinstance(config, dict):
        eff_cfg.update(dict(config))
    return adp.replay_clip(ic, eff_cfg)


def _summarize_eval(results: Sequence[ClipEvalResult]) -> Dict[str, Any]:
    total = len(results)
    passed = sum(1 for r in results if r.passed)
    forbid = sum(len(r.forbidden_fired) for r in results)
    bleed = sum(int(r.bleed_actions) for r in results)
    edge_clamps = sum(int(r.edge_clamps) for r in results)
    jits = [float(r.jitter_rms) for r in results if float(r.jitter_rms) > 0.0]
    avg_jitter = round(sum(jits) / len(jits), 5) if jits else 0.0
    return {
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "pass_rate": round(passed / max(1, total), 3) if total else 0.0,
        "forbidden": forbid,
        "bleed_actions": bleed,
        "avg_jitter_rms": avg_jitter,
        "edge_clamps": edge_clamps,
    }


def evaluate_patch(
    clips: Sequence[ClipLike],
    base_config: Optional[Dict[str, Any]] = None,
    overrides: Optional[Dict[str, Any]] = None,
    *,
    adapter: AdapterLike = None,
    replay_fn: Optional[Callable[[Dict[str, Any], Dict[str, Any]], Dict[str, Any]]] = None,
    sanitize: bool = False,
    bounds: Optional[PatchBounds] = None,
    allow_tradeoff: bool = False,
) -> Dict[str, Any]:
    """Shadow-replay candidate `overrides` against recorded clips without mutating config.

    Enforces a hard zero-regression verdict (`safe_to_apply`):
    - Rejects any patch that introduces ANY new forbidden action.
    - Rejects any patch that regresses ANY previously passing negative/safety clip.
    - Rejects any patch that regresses ANY previously passing clip (unless `allow_tradeoff=True`,
      in which case net pass count still may not drop).
    """
    clip_list = [_coerce_clip(c) for c in clips]
    adp_for_defaults: Optional[BlackBoxAdapter] = None
    if replay_fn is not None:
        adp_for_defaults = GenericAdapter(replay_fn=replay_fn)
    elif adapter is not None:
        adp_for_defaults = resolve_adapter(adapter)
    elif clip_list:
        adp_for_defaults = resolve_adapter(clip_list[0].adapter)
    else:
        adp_for_defaults = GenericAdapter()

    base = dict(adp_for_defaults.default_config())
    if isinstance(base_config, dict):
        base.update(dict(base_config))

    raw_ov = dict(overrides or {})
    stripped_keys: List[str] = []
    if sanitize:
        eff_bounds = bounds if bounds is not None else adp_for_defaults.patch_bounds()
        san_detail = sanitize_patch_detailed(raw_ov, eff_bounds, base_config=base)
        eff_ov = san_detail["sanitized"]
        stripped_keys = san_detail["stripped"]
    else:
        eff_ov = raw_ov

    cand = dict(base)
    cand.update(eff_ov)

    if not clip_list:
        empty_sum = _summarize_eval([])
        return {
            "ok": True,
            "total": 0,
            "overrides": {k: cand[k] for k in eff_ov if cand.get(k) != base.get(k)},
            "stripped_keys": stripped_keys,
            "before": empty_sum,
            "after": empty_sum,
            "delta": {
                "passed": 0,
                "forbidden": 0,
                "bleed_actions": 0,
                "avg_jitter_rms": 0.0,
                "edge_clamps": 0,
            },
            "improved_clips": [],
            "regressed_clips": [],
            "negative_regressions": [],
            "new_forbidden": [],
            "safe_to_apply": True,
            "verdict_reason": "no clips in library yet",
        }

    res_before = [
        evaluate_clip(c, base, adapter=adapter, replay_fn=replay_fn) for c in clip_list
    ]
    res_after = [
        evaluate_clip(c, cand, adapter=adapter, replay_fn=replay_fn) for c in clip_list
    ]
    sum_b = _summarize_eval(res_before)
    sum_a = _summarize_eval(res_after)

    improved: List[str] = []
    regressed: List[str] = []
    neg_regressions: List[str] = []
    new_forbidden: List[Dict[str, Any]] = []

    for clip, rb, ra in zip(clip_list, res_before, res_after):
        cid = ra.clip_id or ra.label
        if not rb.passed and ra.passed:
            improved.append(cid)
        elif rb.passed and not ra.passed:
            regressed.append(cid)
            if _is_negative_clip(clip):
                neg_regressions.append(cid)
        added_f = sorted(set(ra.forbidden_fired) - set(rb.forbidden_fired))
        if added_f:
            new_forbidden.append({"clip": cid, "actions": added_f})

    tradeoff_ok = True if allow_tradeoff else (not regressed)
    safe = (
        (not new_forbidden)
        and (not neg_regressions)
        and tradeoff_ok
        and (sum_a["passed"] >= sum_b["passed"])
    )

    if new_forbidden:
        reason = f"blocked: introduced forbidden actions on {len(new_forbidden)} clip(s)"
    elif neg_regressions:
        reason = f"blocked: regressed negative/safety clip(s) {neg_regressions}"
    elif regressed and not allow_tradeoff:
        reason = f"blocked: regressed passing clip(s) {regressed}"
    elif sum_a["passed"] < sum_b["passed"]:
        reason = f"blocked: net pass count dropped ({sum_b['passed']} -> {sum_a['passed']})"
    else:
        reason = "safe: zero new forbidden actions and zero regressions"

    return {
        "ok": True,
        "total": len(clip_list),
        "overrides": {k: cand[k] for k in eff_ov if cand.get(k) != base.get(k)},
        "stripped_keys": stripped_keys,
        "before": sum_b,
        "after": sum_a,
        "delta": {
            "passed": sum_a["passed"] - sum_b["passed"],
            "forbidden": sum_a["forbidden"] - sum_b["forbidden"],
            "bleed_actions": sum_a["bleed_actions"] - sum_b["bleed_actions"],
            "avg_jitter_rms": round(sum_a["avg_jitter_rms"] - sum_b["avg_jitter_rms"], 5),
            "edge_clamps": sum_a["edge_clamps"] - sum_b["edge_clamps"],
        },
        "improved_clips": improved,
        "regressed_clips": regressed,
        "negative_regressions": neg_regressions,
        "new_forbidden": new_forbidden,
        "safe_to_apply": safe,
        "verdict_reason": reason,
        "clips_before": [r.to_dict() for r in res_before],
        "clips_after": [r.to_dict() for r in res_after],
    }


# ---------------------------------------------------------------------------
# Sovereign AI Patch Proposer (AitherMicroScheduler :8150 + awsh-agent :10001)
# ---------------------------------------------------------------------------


def _read_local_ai_token() -> str:
    for p in (
        Path.home() / ".aither" / "daemon-token",
        Path.home() / ".aither" / "harness_token",
    ):
        try:
            if p.is_file():
                tok = p.read_text(encoding="utf-8", errors="ignore").strip()
                if tok:
                    return tok
        except OSError:
            pass
    return ""


def _parse_ai_patch_json(text: str) -> List[Dict[str, Any]]:
    raw = str(text or "").strip()
    if not raw:
        return []
    m = re.search(r"```(?:json)?\s*(.*?)```", raw, re.S | re.I)
    if m:
        raw = m.group(1).strip()
    if not raw.startswith("["):
        arr_m = re.search(r"\[.*\]", raw, re.S)
        if arr_m:
            raw = arr_m.group(0)
    try:
        parsed = json.loads(raw)
    except Exception:
        return []
    if isinstance(parsed, dict):
        parsed = [parsed]
    if not isinstance(parsed, list):
        return []
    return [x for x in parsed if isinstance(x, dict)]


def _build_fleet_ssl_context() -> Optional[ssl.SSLContext]:
    for cand in (
        os.environ.get("AITHER_CA_BUNDLE", "").strip(),
        str(Path.home() / ".aither" / "tls" / "ca-bundle-with-fleet.pem"),
        str(Path.home() / ".aither" / "aithernet-ca-bundle.pem"),
    ):
        if cand and Path(cand).is_file():
            ctx = ssl.create_default_context(cafile=cand)
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_REQUIRED
            return ctx
    return None


_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})


def _is_loopback_url(url: str) -> bool:
    parsed = urllib.parse.urlparse(str(url or "").strip())
    host = (parsed.hostname or "").strip().lower()
    return host in _LOOPBACK_HOSTS


def _require_http_url(url: str) -> str:
    parsed = urllib.parse.urlparse(str(url or "").strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"AI endpoint URL must use http:// or https://, got {url!r}")
    return str(url).strip()


def _urlopen_local(req: urllib.request.Request, *, timeout: float) -> Any:
    _require_http_url(req.full_url)
    if req.full_url.startswith("https://"):
        ctx = _build_fleet_ssl_context()
        if ctx is not None:
            return urllib.request.urlopen(req, timeout=timeout, context=ctx)  # noqa: S310
    return urllib.request.urlopen(req, timeout=timeout)  # noqa: S310


def _extract_ai_reply_text(obj: Dict[str, Any]) -> str:
    choices = obj.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, dict):
            msg = first.get("message")
            if isinstance(msg, dict) and msg.get("content"):
                return str(msg["content"])
            if first.get("text"):
                return str(first["text"])
    return str(obj.get("reply") or obj.get("response") or obj.get("text") or "")


def _default_ai_router_urls() -> List[str]:
    env_u = os.environ.get("AWBLACKBOX_AI_ROUTER_URL", "").strip()
    if env_u:
        return [u.strip().rstrip("/") for u in env_u.split(",") if u.strip()]
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return []
    return ["http://127.0.0.1:8150"]


def propose_ai_patches(
    findings: Sequence[Dict[str, Any]],
    config: Dict[str, Any],
    *,
    bounds: Optional[PatchBounds] = None,
    recent_frames: Optional[Sequence[Dict[str, Any]]] = None,
    live_kpis: Optional[Dict[str, Any]] = None,
    router_url: Optional[str] = None,
    agent_url: str = "http://127.0.0.1:10001",
    model: Optional[str] = None,
    timeout_s: float = 10.0,
) -> Dict[str, Any]:
    """Query sovereign OpenAI-compatible AitherMicroScheduler (`:8150`, `aitherzeal-35b`)
    with automatic fallback to local `awsh-agent` (`:10001`) to synthesize 1-3 tuning patches.

    Every proposed override is strictly filtered and clamped by `sanitize_patch()` and
    must still pass `evaluate_patch()` zero-regression shadow replay before application.
    """
    base_url = str(
        agent_url or os.environ.get("AWBLACKBOX_AGENT_URL", "http://127.0.0.1:10001")
    ).rstrip("/")
    target_model = (
        str(model or os.environ.get("AWBLACKBOX_AI_MODEL", "aitherzeal-35b")).strip()
        or "aitherzeal-35b"
    )
    compact_findings = [
        {
            "category": f.get("category"),
            "label": f.get("label"),
            "summary": str(f.get("summary") or "")[:150],
        }
        for f in list(findings or ())[:6]
    ]
    eff_bounds = bounds if bounds is not None else GenericAdapter().patch_bounds()
    key_specs: Dict[str, Any] = {}
    for k, (lo, hi) in list(eff_bounds.numeric_bounds.items())[:14]:
        if k in config:
            key_specs[k] = {"cur": config[k], "bounds": [lo, hi]}
    if not key_specs:
        for k, v in list(config.items())[:12]:
            if isinstance(v, (int, float)) and not isinstance(v, bool) and not _is_immutable_safety_key(k, eff_bounds):
                key_specs[k] = {"cur": v}

    scrubbed_frames = scrub_media_payload(list(recent_frames or ())[-6:])
    sys_msg = (
        "You tune zero-video perception/control thresholds for awblackbox. "
        "Return ONLY a JSON array of 1 to 3 patch objects: "
        '[{"name":"short_slug","rationale":"1 sentence","overrides":{"key":0.5}}]. '
        "Never propose boolean safety overrides. No markdown fences or prose."
    )
    user_msg = (
        f"Params: {json.dumps(key_specs, separators=(',', ':'))}. "
        f"Findings: {json.dumps(compact_findings, separators=(',', ':'))}."
    )
    if live_kpis:
        user_msg += f" KPIs: {json.dumps(scrub_media_payload(live_kpis), separators=(',', ':'))[:260]}."
    if scrubbed_frames:
        user_msg += f" Frames: {json.dumps(scrubbed_frames, separators=(',', ':'))[:260]}."

    router_urls = (
        [str(router_url).rstrip("/")]
        if router_url
        else (_default_ai_router_urls() if base_url == "http://127.0.0.1:10001" else [])
    )
    tok = _read_local_ai_token()
    last_err = ""
    reply_text = ""
    source_used = "awsh_agent"
    model_used = ""

    # 1) Sovereign OpenAI-compatible router lane (AitherMicroScheduler :8150 -> aitherzeal-35b)
    for r_url in router_urls:
        try:
            safe_r_url = _require_http_url(r_url)
        except ValueError as exc:
            last_err = str(exc)
            continue
        chat_url = (
            safe_r_url
            if safe_r_url.endswith("/v1/chat/completions")
            else f"{safe_r_url}/v1/chat/completions"
        )
        r_headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "X-Aither-Priority": "interactive",
        }
        # Only attach the local daemon token to loopback endpoints so an untrusted
        # external router_url can never exfiltrate ~/.aither/daemon-token.
        if tok and _is_loopback_url(chat_url):
            r_headers["X-Aither-Local-Token"] = tok
        r_body = json.dumps(
            {
                "model": target_model,
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": user_msg},
                ],
                "max_tokens": 280,
                "temperature": 0.1,
            }
        ).encode("utf-8")
        req_r = urllib.request.Request(chat_url, data=r_body, headers=r_headers, method="POST")
        try:
            with _urlopen_local(req_r, timeout=max(2.0, min(6.0, float(timeout_s)))) as resp:
                obj = json.loads(resp.read().decode("utf-8", errors="ignore") or "{}")
            txt = _extract_ai_reply_text(obj)
            if _parse_ai_patch_json(txt):
                reply_text = txt
                source_used = "aither_router"
                model_used = str(obj.get("model") or target_model)
                break
            last_err = f"router {safe_r_url} returned unparseable reply"
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"

    # 2) Fallback to local awsh-agent (:10001 /chat)
    if not reply_text:
        try:
            safe_base = _require_http_url(base_url)
        except ValueError as exc:
            return {
                "ok": False,
                "candidates": [],
                "source": "none",
                "error": last_err or str(exc),
            }
        chat_fallback = f"{safe_base}/chat"
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if tok and _is_loopback_url(chat_fallback):
            headers["X-Aither-Local-Token"] = tok
        body = json.dumps(
            {"message": f"{sys_msg} {user_msg}", "session_id": "awblackbox-ai-autotune"}
        ).encode("utf-8")
        req = urllib.request.Request(chat_fallback, data=body, headers=headers, method="POST")
        try:
            with _urlopen_local(req, timeout=max(1.5, min(5.0, float(timeout_s)))) as resp:
                obj = json.loads(resp.read().decode("utf-8", errors="ignore") or "{}")
            reply_text = _extract_ai_reply_text(obj)
            source_used = "awsh_agent"
            model_used = str(obj.get("model") or "")
        except Exception as exc:
            return {
                "ok": False,
                "candidates": [],
                "source": "none",
                "error": last_err or f"{type(exc).__name__}: {exc}",
            }

    raw_items = _parse_ai_patch_json(reply_text)
    candidates: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw_items[:3]):
        san = sanitize_patch_detailed(item.get("overrides"), eff_bounds, base_config=config)
        clean = san["sanitized"]
        if not clean:
            continue
        changed = {k: v for k, v in clean.items() if config.get(k) != v}
        if not changed:
            continue
        slug = sanitize_slug(str(item.get("name") or f"ai_patch_{idx + 1}"))
        cand_obj: Dict[str, Any] = {
            "name": f"ai_{slug}",
            "rationale": str(item.get("rationale") or "")[:200],
            "overrides": changed,
            "stripped_keys": san["stripped"],
            "source": source_used,
        }
        if model_used:
            cand_obj["model"] = model_used
        candidates.append(cand_obj)

    return {
        "ok": True,
        "candidates": candidates,
        "raw_count": len(raw_items),
        "source": source_used,
        "model": model_used,
        "error": "" if candidates else (last_err or "no valid sanitized patches returned"),
    }


# ---------------------------------------------------------------------------
# Code-Level Escalation & Root-Cause Diagnosis + Auto-Tuner
# ---------------------------------------------------------------------------


def code_level_escalation(
    clip: ClipLike,
    eval_result: ClipEvalResult,
    *,
    adapter_name: str = "",
    library_dir: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    """Emit a ready-to-paste `pytest` reproducer when no parameter patch can fix a clean incident."""
    ic = _coerce_clip(clip)
    if eval_result.passed:
        return None
    if eval_result.low_visibility or float(eval_result.signal_ratio) < 0.45:
        return None

    cid_safe = sanitize_slug(ic.id)
    adp = str(adapter_name or ic.adapter or "generic")
    lib_arg = f"Path({str(library_dir)!r})" if library_dir is not None else ""
    path_import = "    from pathlib import Path\n" if library_dir is not None else ""
    reproducer = (
        f"def test_incident_{cid_safe}():\n"
        f"{path_import}"
        f"    from awblackbox.replay import IncidentLibrary, evaluate_clip\n"
        f"    clip = IncidentLibrary({lib_arg}).load_clip({ic.id!r})\n"
        f"    assert clip is not None, 'incident clip not found in library'\n"
        f"    res = evaluate_clip(clip, adapter={adp!r})\n"
        f"    assert res.passed, res.to_dict()\n"
    )
    return {
        "required": True,
        "clip_id": ic.id,
        "label": ic.label,
        "adapter": adp,
        "incident_kind": ic.incident_kind,
        "reason": (
            f"Incident clip '{ic.id}' has clean sensor visibility "
            f"(signal_ratio={eval_result.signal_ratio}) yet no safe config threshold patch "
            "resolved it without regressing existing clips — requires FSM/logic code fix."
        ),
        "observed_actions": dict(eval_result.action_counts),
        "forbidden_fired": list(eval_result.forbidden_fired),
        "pytest_reproducer": reproducer,
    }


def diagnose_clips(
    clips: Sequence[ClipLike],
    base_config: Optional[Dict[str, Any]] = None,
    *,
    adapter: AdapterLike = None,
    incident_clip: Optional[ClipLike] = None,
    live_kpis: Optional[Dict[str, Any]] = None,
    use_ai: bool = False,
    recent_frames: Optional[Sequence[Dict[str, Any]]] = None,
    router_url: Optional[str] = None,
    agent_url: str = "http://127.0.0.1:10001",
    library_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Structured root-cause diagnosis across incident clips, live KPIs, and optional AI proposals."""
    clip_list = [_coerce_clip(c) for c in clips]
    inc: Optional[IncidentClip] = _coerce_clip(incident_clip) if incident_clip is not None else None
    if inc is not None and not any(c.id == inc.id for c in clip_list):
        clip_list.append(inc)

    adp = resolve_adapter(
        adapter if adapter is not None else (inc.adapter if inc is not None else (clip_list[0].adapter if clip_list else "generic"))
    )
    cfg = dict(adp.default_config())
    if isinstance(base_config, dict):
        cfg.update(dict(base_config))
    bounds = adp.patch_bounds()

    evals = [evaluate_clip(c, cfg, adapter=adp) for c in clip_list]
    findings: List[Dict[str, Any]] = []
    candidate_bundles: List[Tuple[str, Dict[str, Any]]] = []
    seen_bundles: set[str] = set()

    def _add_bundle(name: str, patch: Dict[str, Any]) -> None:
        clean = sanitize_patch(patch, bounds, base_config=cfg)
        diff_only = {k: v for k, v in clean.items() if cfg.get(k) != v}
        if not diff_only:
            return
        sig = json.dumps(diff_only, sort_keys=True)
        if sig in seen_bundles:
            return
        seen_bundles.add(sig)
        candidate_bundles.append((name, diff_only))

    for clip, ev in zip(clip_list, evals):
        if ev.low_visibility:
            findings.append(
                {
                    "category": "low_visibility_dropout",
                    "severity": "info",
                    "clip_id": clip.id,
                    "label": clip.label,
                    "summary": (
                        f"Clip '{clip.id}' had signal_ratio={ev.signal_ratio} — sensor dropout "
                        "at capture time, not a threshold error."
                    ),
                    "evidence": {"signal_ratio": ev.signal_ratio},
                }
            )
            continue

        domain_findings = adp.diagnose_finding(clip, ev, cfg) or []
        for df in domain_findings:
            if not isinstance(df, dict):
                continue
            cleaned_f = dict(df)
            bundles = cleaned_f.pop("candidate_bundles", None)
            findings.append(cleaned_f)
            if isinstance(bundles, list):
                for b in bundles:
                    if isinstance(b, dict) and isinstance(b.get("overrides"), dict):
                        _add_bundle(str(b.get("name") or "adapter_patch"), b["overrides"])

        if not ev.passed and not domain_findings:
            findings.append(
                {
                    "category": "unexplained_clip_failure",
                    "severity": "high",
                    "clip_id": clip.id,
                    "label": clip.label,
                    "summary": (
                        f"Clip '{clip.id}' failed (forbidden={ev.forbidden_fired}, "
                        f"actions={ev.action_counts})."
                    ),
                    "evidence": {
                        "forbidden_fired": ev.forbidden_fired,
                        "action_counts": ev.action_counts,
                    },
                }
            )

    # Live KPI anomaly findings
    kpis = live_kpis if isinstance(live_kpis, dict) else {}
    for anom in kpis.get("anomalies") or []:
        an = str(anom)
        findings.append(
            {
                "category": f"live_{sanitize_slug(an)}",
                "severity": "high" if an in ("high_jitter", "high_undo_after_action") else "medium",
                "clip_id": "live_stream",
                "label": an,
                "summary": f"Live flight ring triggered passive anomaly '{an}'.",
                "evidence": {k: kpis.get(k) for k in ("jitter_rms", "unknown_rate", "stuck_standby_rate", "undo_after_action_count") if k in kpis},
            }
        )
        if an == "high_jitter" and "smoothing_alpha" in bounds.numeric_bounds:
            cur_a = float(cfg.get("smoothing_alpha", 1.0))
            _add_bundle("damp_live_jitter", {"smoothing_alpha": round(max(0.1, cur_a * 0.6), 3)})

    ai_proposals: Optional[Dict[str, Any]] = None
    if use_ai:
        ai_proposals = propose_ai_patches(
            findings,
            cfg,
            bounds=bounds,
            recent_frames=recent_frames,
            live_kpis=live_kpis,
            router_url=router_url,
            agent_url=agent_url,
        )
        for cand in ai_proposals.get("candidates") or []:
            _add_bundle(str(cand.get("name") or "ai_patch"), dict(cand.get("overrides") or {}))

    escalation: Optional[Dict[str, Any]] = None
    if inc is not None:
        inc_ev = evaluate_clip(inc, cfg, adapter=adp)
        if not inc_ev.passed and not inc_ev.low_visibility and float(inc_ev.signal_ratio) >= 0.45:
            any_fixed = False
            for _bname, bpatch in candidate_bundles:
                pe = evaluate_patch(clip_list, cfg, bpatch, adapter=adp)
                if pe["safe_to_apply"] and inc.id in pe["improved_clips"]:
                    any_fixed = True
                    break
            if not any_fixed:
                escalation = code_level_escalation(
                    inc,
                    inc_ev,
                    adapter_name=adp.name,
                    library_dir=library_dir,
                )

    return {
        "ok": True,
        "adapter": adp.name,
        "summary": _summarize_eval(evals),
        "findings": findings,
        "candidate_bundles": [{"name": n, "overrides": p} for n, p in candidate_bundles],
        "ai_proposals": ai_proposals,
        "code_level_escalation": escalation,
    }


def auto_tune(
    clips: Sequence[ClipLike],
    base_config: Optional[Dict[str, Any]] = None,
    *,
    adapter: AdapterLike = None,
    incident_clip: Optional[ClipLike] = None,
    live_kpis: Optional[Dict[str, Any]] = None,
    use_ai: bool = False,
    time_budget_s: float = 5.0,
    zero_regression: bool = True,
    recent_frames: Optional[Sequence[Dict[str, Any]]] = None,
    router_url: Optional[str] = None,
    agent_url: str = "http://127.0.0.1:10001",
    library_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Time-bounded, diagnosis-guided, zero-regression shadow-replay self-tuner."""
    t_start = time.monotonic()
    budget = max(0.5, min(15.0, float(time_budget_s)))
    clip_list = [_coerce_clip(c) for c in clips]
    inc: Optional[IncidentClip] = _coerce_clip(incident_clip) if incident_clip is not None else None
    if inc is not None and not any(c.id == inc.id for c in clip_list):
        clip_list.append(inc)
    if not clip_list:
        return {"ok": False, "error": "no incident clips available to tune against"}

    adp = resolve_adapter(
        adapter if adapter is not None else (inc.adapter if inc is not None else clip_list[0].adapter)
    )
    base = dict(adp.default_config())
    if isinstance(base_config, dict):
        base.update(dict(base_config))

    diag = diagnose_clips(
        clip_list,
        base,
        adapter=adp,
        incident_clip=inc,
        live_kpis=live_kpis,
        use_ai=use_ai,
        recent_frames=recent_frames,
        router_url=router_url,
        agent_url=agent_url,
        library_dir=library_dir,
    )

    def _score_tuple(summary: Dict[str, Any]) -> Tuple[int, int, int, int, int]:
        return (
            int(summary["passed"]),
            -int(summary["forbidden"]),
            -int(summary["bleed_actions"]),
            -int(round(float(summary["avg_jitter_rms"]) * 10000.0)),
            -int(summary["edge_clamps"]),
        )

    base_eval = evaluate_patch(clip_list, base, {}, adapter=adp)
    best_overrides: Dict[str, Any] = {}
    best_eval = base_eval
    best_score = _score_tuple(base_eval["before"])
    chosen_bundles: List[str] = []
    evals_run = 1

    for bundle in diag.get("candidate_bundles") or []:
        if (time.monotonic() - t_start) >= budget:
            break
        ov = dict(bundle.get("overrides") or {})
        merged = dict(best_overrides)
        merged.update(ov)
        pe = evaluate_patch(
            clip_list,
            base,
            merged,
            adapter=adp,
            sanitize=True,
            allow_tradeoff=not zero_regression,
        )
        evals_run += 1
        if zero_regression and not pe["safe_to_apply"]:
            continue
        sc = _score_tuple(pe["after"])
        if sc > best_score:
            best_score = sc
            best_overrides = dict(pe["overrides"])
            best_eval = pe
            chosen_bundles.append(str(bundle.get("name") or "bundle"))

    return {
        "ok": True,
        "adapter": adp.name,
        "improved": bool(best_overrides),
        "recommended_overrides": best_overrides,
        "chosen_bundles": chosen_bundles,
        "evals_run": evals_run,
        "elapsed_s": round(time.monotonic() - t_start, 3),
        "before": best_eval["before"],
        "after": best_eval["after"],
        "delta": best_eval["delta"],
        "safe_to_apply": best_eval["safe_to_apply"],
        "verdict_reason": best_eval["verdict_reason"],
        "findings": diag["findings"],
        "code_level_escalation": diag["code_level_escalation"],
    }
