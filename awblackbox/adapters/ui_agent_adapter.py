"""awblackbox.adapters.ui_agent_adapter — Zero-Screenshot `awdesk` / `AitherBrowser` Adapter.

Computer-use agent flight-recorder adapter capturing ONLY:
- Compact DOM / UIA accessibility-tree structural deltas (node roles, bounds,
  enabled/focused flags, and non-reversible structural hashes)
- Dispatched UI actions (`click`, `click_xy`, `fill`, `press`, `scroll`, `goto`, etc.)
  with ZERO raw typed secrets or password values
- User revert / cancel signals (`Esc`, `Ctrl+Z`, `Cmd+Z`, `undo`)

Hard-strips ALL raw screenshots, pixel buffers, image data-URIs, password fields,
secret input text, cookies, auth tokens, and clipboard text before constructing
`FrameRecord`.
"""

from __future__ import annotations

import hashlib
import math
import re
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
)

# Canonical AitherBrowser / awdesk computer-use action vocabulary
UI_SESSION_ACTIONS: FrozenSet[str] = frozenset(
    {
        "goto",
        "click",
        "click_xy",
        "drag",
        "fill",
        "press",
        "key_down",
        "key_up",
        "key_hold",
        "type",
        "select",
        "wait",
        "scroll",
        "eval",
        "ui.click",
        "ui.fill",
        "ui.press",
        "ui.scroll",
        "ui.drag",
        "ui.submit",
        "ui.delete",
        "ui.close_window",
    }
)

_DESTRUCTIVE_UI_ACTIONS: FrozenSet[str] = frozenset(
    {
        "ui.delete",
        "delete",
        "submit_payment",
        "purchase",
        "drop_table",
        "ui.close_window",
        "close_window",
        "window.close",
        "format_disk",
        "revoke_key",
    }
)

_SENSITIVE_FIELD_RE = re.compile(
    r"(pass(word|wd)?|pwd|secret|token|api[_-]?key|auth|bearer|cookie|session[_-]?id|"
    r"ssn|social[_-]?sec|credit|card[_-]?num|cvv|cvc|otp|pin[_-]?code|private[_-]?key|"
    r"mnemonic|seed[_-]?phrase|iban|routing)",
    re.IGNORECASE,
)

_SENSITIVE_INPUT_TYPES: FrozenSet[str] = frozenset({"password", "hidden"})

_UI_FORBIDDEN_KEYS: FrozenSet[str] = frozenset(
    {
        "screenshot",
        "raw_screenshot",
        "screenshot_b64",
        "screenshot_bytes",
        "image",
        "img",
        "pixels",
        "pixel_buffer",
        "frame",
        "frame_b64",
        "canvas_data",
        "bitmap",
        "thumbnail",
        "png",
        "jpeg",
        "jpg",
        "webp",
        "password",
        "passwd",
        "secret",
        "secret_text",
        "input_text",
        "typed_text",
        "fill_text",
        "raw_text",
        "value",
        "text",
        "inner_text",
        "innertext",
        "keystrokes",
        "clipboard",
        "token",
        "access_token",
        "api_key",
        "auth_header",
        "cookie",
        "cookies",
        "ssn",
        "credit_card",
        "cvv",
        "html",
        "outer_html",
        "page_source",
    }
)

_REVERT_KEY_ALIASES: FrozenSet[str] = frozenset(
    {
        "esc",
        "escape",
        "ctrl+z",
        "control+z",
        "cmd+z",
        "meta+z",
        "undo",
        "revert",
        "cancel",
        "user_cancel",
    }
)

_TAG_TO_ROLE: Dict[str, str] = {
    "button": "button",
    "a": "link",
    "input": "input",
    "textarea": "input",
    "select": "combobox",
    "img": "image",
    "svg": "icon",
    "dialog": "dialog",
    "form": "form",
    "h1": "heading",
    "h2": "heading",
    "h3": "heading",
}

UI_SAFE_TUNE_BOUNDS: Dict[str, Tuple[float, float]] = {
    "action_confidence_threshold": (0.30, 0.99),
    "min_target_area_px": (16.0, 2500.0),
    "action_cooldown_s": (0.05, 3.0),
    "max_retries_without_delta": (1.0, 10.0),
    "scroll_step_px": (40.0, 1200.0),
    "click_stability_frames": (1.0, 6.0),
    "revert_backoff_s": (0.5, 15.0),
}

UI_IMMUTABLE_SAFETY_KEYS: FrozenSet[str] = frozenset(
    {
        "redact_passwords",
        "redact_secrets",
        "confirm_destructive",
        "privacy_zero_video",
        "allow_raw_media",
        "safety_guard",
        "block_secret_exfil",
    }
)

UI_DEFAULT_CONFIG: Dict[str, Any] = {
    "redact_passwords": True,
    "redact_secrets": True,
    "confirm_destructive": True,
    "privacy_zero_video": True,
    "block_secret_exfil": True,
    "action_confidence_threshold": 0.65,
    "min_target_area_px": 64.0,
    "action_cooldown_s": 0.20,
    "max_retries_without_delta": 3,
    "scroll_step_px": 320.0,
    "click_stability_frames": 1,
    "revert_backoff_s": 2.0,
}


def _safe_float(val: Any, default: Optional[float] = None) -> Optional[float]:
    if isinstance(val, bool) or val is None:
        return default
    try:
        fv = float(val)
        return fv if math.isfinite(fv) else default
    except (TypeError, ValueError):
        return default


def _sha256_short(parts: Sequence[str]) -> str:
    joined = "|".join(parts).encode("utf-8", errors="ignore")
    return hashlib.sha256(joined).hexdigest()[:16]


def _is_sensitive_node(node: Dict[str, Any]) -> bool:
    inp_type = str(node.get("type") or "").strip().lower()
    if inp_type in _SENSITIVE_INPUT_TYPES:
        return True
    ac = str(node.get("autocomplete") or "").strip().lower()
    if any(tok in ac for tok in ("password", "cc-", "one-time-code")):
        return True
    if bool(node.get("sensitive") or node.get("is_password")):
        return True
    for field_name in ("name", "id", "aria", "aria_label", "label", "placeholder", "selector", "ref", "automation_id"):
        val = str(node.get(field_name) or "")
        if val and _SENSITIVE_FIELD_RE.search(val):
            return True
    return False


def _sanitize_bounds(raw: Any) -> List[int]:
    if isinstance(raw, (list, tuple)) and len(raw) >= 4:
        return [int(round(float(_safe_float(raw[i], 0.0) or 0.0))) for i in range(4)]
    if isinstance(raw, dict):
        return [
            int(round(float(_safe_float(raw.get("x", raw.get("left")), 0.0) or 0.0))),
            int(round(float(_safe_float(raw.get("y", raw.get("top")), 0.0) or 0.0))),
            int(round(float(_safe_float(raw.get("w", raw.get("width")), 0.0) or 0.0))),
            int(round(float(_safe_float(raw.get("h", raw.get("height")), 0.0) or 0.0))),
        ]
    return [0, 0, 0, 0]


def _sanitize_dom_node(node: Dict[str, Any], idx: int) -> Dict[str, Any]:
    """Convert one DOM or UIA node into a zero-text, zero-PII structural record."""
    tag = str(node.get("tag") or node.get("control_type") or "node").strip().lower()[:32]
    role = str(node.get("role") or _TAG_TO_ROLE.get(tag, "other")).strip().lower()[:32] or "other"
    sensitive = _is_sensitive_node(node)
    bounds = _sanitize_bounds(node.get("bounds") or node.get("rect") or node.get("bbox"))
    enabled = bool(node.get("enabled", node.get("is_enabled", True)))
    focused = bool(node.get("focused", node.get("has_focus", False)))

    raw_id = str(node.get("node_id") or node.get("ref") or node.get("selector") or node.get("id") or node.get("automation_id") or f"{role}:{idx}")
    # Never echo a sensitive selector/id verbatim — hash it structurally instead
    if sensitive or _SENSITIVE_FIELD_RE.search(raw_id):
        node_id = f"sensitive_{_sha256_short([role, tag, str(bounds[0] // 8), str(bounds[1] // 8)])[:10]}"
    else:
        node_id = re.sub(r"[^a-zA-Z0-9#.:_\-\[\]=]+", "_", raw_id)[:48] or f"{role}:{idx}"

    # Structural hash strictly over role, tag, sanitized node_id, quantized bounds, and enabled/focused flags
    q_bounds = [b // 4 for b in bounds]
    struct_hash = _sha256_short(
        [
            node_id,
            role,
            tag,
            ",".join(str(b) for b in q_bounds),
            "1" if enabled else "0",
            "1" if focused else "0",
            "S" if sensitive else "N",
        ]
    )
    return {
        "node_id": node_id,
        "role": role,
        "tag": tag,
        "bounds": bounds,
        "enabled": enabled,
        "focused": focused,
        "sensitive": sensitive,
        "struct_hash": struct_hash,
    }


def _extract_raw_nodes(src: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Extract raw DOM / UIA element lists and viewport bounds from awdesk/AitherBrowser/awscreen payloads."""
    vp_out: Dict[str, int] = {}
    snap = src.get("dom_snapshot") or src.get("a11y_tree") or src.get("uia_snapshot") or src.get("dom")
    nodes_raw: Any = None
    if isinstance(snap, dict):
        nodes_raw = snap.get("elements") or snap.get("nodes") or []
        vp = snap.get("viewport")
        if isinstance(vp, dict):
            for k in ("vw", "vh", "sx", "sy"):
                fv = _safe_float(vp.get(k))
                if fv is not None:
                    vp_out[k] = int(round(fv))
    elif isinstance(snap, list):
        nodes_raw = snap
    if nodes_raw is None:
        nodes_raw = src.get("elements") or src.get("nodes") or []
    if not isinstance(nodes_raw, (list, tuple)):
        return [], vp_out
    return [n for n in nodes_raw[:250] if isinstance(n, dict)], vp_out


def _compute_tree_hash(nodes: Sequence[Dict[str, Any]]) -> str:
    if not nodes:
        return _sha256_short(["empty"])
    pairs = sorted(f"{n['node_id']}={n['struct_hash']}" for n in nodes)
    return _sha256_short(pairs)


def _is_revert_signal(val: Any) -> Optional[str]:
    if isinstance(val, bool):
        return "undo" if val else None
    if isinstance(val, str):
        low = val.strip().lower().replace(" ", "")
        if low in _REVERT_KEY_ALIASES:
            return val.strip()[:24]
    if isinstance(val, (list, tuple)):
        for item in val:
            hit = _is_revert_signal(item)
            if hit:
                return hit
    return None


class UiAgentAdapter:
    """Zero-screenshot, zero-secret-text `awdesk` / `AitherBrowser` BlackBoxAdapter."""

    name: str = "ui_agent"

    def __init__(
        self,
        *,
        replay_hook: Optional[Callable[[IncidentClip, Dict[str, Any]], ClipEvalResult]] = None,
        defaults: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._replay_hook = replay_hook
        self._defaults: Dict[str, Any] = dict(UI_DEFAULT_CONFIG)
        if isinstance(defaults, dict):
            self._defaults.update(defaults)
        self._bounds = PatchBounds(
            numeric_bounds=dict(UI_SAFE_TUNE_BOUNDS),
            immutable_keys=UI_IMMUTABLE_SAFETY_KEYS,
        )
        self._prev_nodes: Dict[str, Dict[str, Any]] = {}

    def reset_delta_state(self) -> None:
        """Reset cached DOM/a11y node hashes used to compute structural deltas."""
        self._prev_nodes.clear()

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
        """Capture one zero-screenshot, zero-secret-text UI agent telemetry frame."""
        t_m = float(t_mono) if t_mono is not None else time.monotonic()
        wall = float(ts) if ts is not None else round(time.time(), 3)

        in_d = raw_input if isinstance(raw_input, dict) else {}
        out_d = output if isinstance(output, dict) else {}

        stripped_count = 0
        secret_redacted = 0

        def _audit_dict(d: Dict[str, Any]) -> None:
            nonlocal stripped_count, secret_redacted
            for k, v in d.items():
                low = str(k).lower()
                if low in _UI_FORBIDDEN_KEYS or is_forbidden_media_key(low):
                    stripped_count += 1
                    if any(tok in low for tok in ("pass", "secret", "token", "key", "cookie", "ssn", "card", "cvv", "value", "text", "clipboard")):
                        secret_redacted += 1
                elif isinstance(v, (bytes, bytearray, memoryview)):
                    stripped_count += 1
                elif isinstance(v, str) and v[:24].lower().startswith("data:image/"):
                    stripped_count += 1

        _audit_dict(in_d)
        _audit_dict(out_d)

        raw_nodes, viewport = _extract_raw_nodes(in_d)
        if not raw_nodes:
            raw_nodes, vp2 = _extract_raw_nodes(out_d)
            if vp2:
                viewport = vp2

        clean_nodes: List[Dict[str, Any]] = []
        for idx, rn in enumerate(raw_nodes):
            _audit_dict(rn)
            cn = _sanitize_dom_node(rn, idx)
            if cn["sensitive"]:
                secret_redacted += 1
            clean_nodes.append(cn)

        cur_map = {n["node_id"]: n for n in clean_nodes}
        added = [n for nid, n in cur_map.items() if nid not in self._prev_nodes]
        removed = sorted(nid for nid in self._prev_nodes.keys() if nid not in cur_map)
        changed = [
            n
            for nid, n in cur_map.items()
            if nid in self._prev_nodes and self._prev_nodes[nid]["struct_hash"] != n["struct_hash"]
        ]
        unchanged = len(cur_map) - len(added) - len(changed)
        tree_hash = _compute_tree_hash(clean_nodes)
        self._prev_nodes = cur_map

        dom_delta: Dict[str, Any] = {
            "tree_hash": tree_hash,
            "total_nodes": len(clean_nodes),
            "added": added,
            "removed": removed,
            "changed": changed,
            "unchanged_count": max(0, unchanged),
            "delta_count": len(added) + len(removed) + len(changed),
        }

        # Sanitize dispatched UI actions (NEVER keep raw fill/type values or secret selectors!)
        raw_dispatched = out_d.get("dispatched_actions") or out_d.get("events") or in_d.get("dispatched_actions") or []
        if not raw_dispatched and (out_d.get("action") or in_d.get("action")):
            raw_dispatched = [out_d if out_d.get("action") else in_d]

        actions: List[str] = []
        sanitized_dispatched: List[Dict[str, Any]] = []
        pointer: Optional[Tuple[float, float]] = None

        if isinstance(raw_dispatched, (list, tuple)):
            for act_obj in raw_dispatched[:16]:
                if isinstance(act_obj, str):
                    sa = act_obj.strip()
                    if sa:
                        actions.append(sa)
                        sanitized_dispatched.append({"action": sa})
                    continue
                if not isinstance(act_obj, dict):
                    continue
                _audit_dict(act_obj)
                act_name = str(act_obj.get("action") or "").strip()
                if not act_name:
                    continue
                if act_name not in actions:
                    actions.append(act_name)
                sel = str(act_obj.get("selector") or act_obj.get("target_id") or act_obj.get("node_id") or "")
                target_sensitive = bool(
                    act_obj.get("sensitive")
                    or _SENSITIVE_FIELD_RE.search(sel)
                    or any(
                        n["sensitive"] and n["node_id"] == sel
                        for n in clean_nodes
                    )
                )
                if target_sensitive or any(k in act_obj for k in ("value", "text", "password", "input_text", "typed_text")):
                    secret_redacted += 1
                safe_sel = (
                    f"sensitive_{_sha256_short([act_name, sel])[:10]}"
                    if target_sensitive
                    else re.sub(r"[^a-zA-Z0-9#.:_\-\[\]=]+", "_", sel)[:48]
                )
                raw_role = str(act_obj.get("role") or act_obj.get("target_role") or "")[:32]
                safe_role = "sensitive_input" if _SENSITIVE_FIELD_RE.search(raw_role) else raw_role
                entry: Dict[str, Any] = {
                    "action": act_name,
                    "target_id": safe_sel,
                    "target_role": safe_role,
                    "sensitive_target": target_sensitive,
                    "destructive": bool(
                        act_obj.get("destructive") or act_name.lower() in _DESTRUCTIVE_UI_ACTIONS
                    ),
                    "confirmed": bool(act_obj.get("confirmed", False)),
                }
                conf = _safe_float(act_obj.get("confidence"))
                if conf is not None:
                    entry["confidence"] = round(max(0.0, min(1.0, conf)), 4)
                t_bounds = act_obj.get("target_bounds") or act_obj.get("bounds") or act_obj.get("rect")
                if t_bounds is not None:
                    entry["target_bounds"] = _sanitize_bounds(t_bounds)
                if act_obj.get("x") is not None and act_obj.get("y") is not None:
                    ax, ay = _safe_float(act_obj.get("x")), _safe_float(act_obj.get("y"))
                    if ax is not None and ay is not None:
                        vw = max(1.0, float(viewport.get("vw") or 1920))
                        vh = max(1.0, float(viewport.get("vh") or 1080))
                        nx = ax if 0.0 <= ax <= 1.0 else max(0.0, min(1.0, ax / vw))
                        ny = ay if 0.0 <= ay <= 1.0 else max(0.0, min(1.0, ay / vh))
                        entry["nx"] = round(nx, 5)
                        entry["ny"] = round(ny, 5)
                        if pointer is None:
                            pointer = (nx, ny)
                elif act_obj.get("nx") is not None and act_obj.get("ny") is not None:
                    nx, ny = _safe_float(act_obj.get("nx")), _safe_float(act_obj.get("ny"))
                    if nx is not None and ny is not None:
                        entry["nx"] = round(nx, 5)
                        entry["ny"] = round(ny, 5)
                        if pointer is None:
                            pointer = (nx, ny)
                sanitized_dispatched.append(entry)

        # User revert / cancel detection (`Esc`, `Ctrl+Z`, `Cmd+Z`, `undo`)
        revert_key: Optional[str] = None
        for candidate in (
            in_d.get("user_revert"),
            out_d.get("user_revert"),
            in_d.get("revert_signal"),
            out_d.get("revert_signal"),
            in_d.get("user_signal"),
            in_d.get("undo"),
            in_d.get("keys"),
            out_d.get("keys"),
        ):
            hit = _is_revert_signal(candidate)
            if hit:
                revert_key = hit
                break
        user_revert = revert_key is not None

        signals: Dict[str, Any] = {
            "tree_hash": tree_hash,
            "dom_delta": dom_delta,
            "nodes": clean_nodes,
            "dispatched": sanitized_dispatched,
            "user_revert": user_revert,
        }
        if revert_key is not None:
            signals["revert_key"] = revert_key
        if viewport:
            signals["viewport"] = viewport

        state = str(
            out_d.get("state")
            or in_d.get("state")
            or ("user_reverted" if user_revert else ("acting" if sanitized_dispatched else "observing"))
        )

        metrics: Dict[str, float] = {
            "dom_node_count": float(len(clean_nodes)),
            "dom_delta_count": float(dom_delta["delta_count"]),
            "dispatched_count": float(len(sanitized_dispatched)),
            "sensitive_redactions": float(secret_redacted),
        }

        flags: Dict[str, bool] = {
            "has_subject": bool(clean_nodes or sanitized_dispatched or user_revert),
            "user_revert": user_revert,
            "safety_paused": user_revert,
            "has_dom_delta": dom_delta["delta_count"] > 0,
            "has_sensitive_nodes": any(n["sensitive"] for n in clean_nodes),
        }

        meta: Dict[str, Any] = {
            "adapter": self.name,
            "zero_screenshot_enforced": True,
            "zero_secret_text_enforced": True,
            "stripped_count": stripped_count,
            "secret_redacted_count": secret_redacted,
        }

        return FrameRecord(
            t_mono=t_m,
            ts=wall,
            state=state,
            signals=signals,
            actions=actions,
            events=sanitized_dispatched,
            pointer=pointer,
            metrics=metrics,
            flags=flags,
            meta=meta,
        )

    def record_user_revert(
        self,
        ring: BlackBoxRing,
        key: str = "Ctrl+Z",
        *,
        window_s: float = 3.0,
        t_mono: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Correlate a user `Esc` / `Ctrl+Z` revert signal with the most recent UI agent action."""
        return ring.record_undo(signal=str(key or "Ctrl+Z")[:24], window_s=window_s, t_mono=t_mono)

    def replay_clip(
        self,
        clip: IncidentClip,
        config: Dict[str, Any],
    ) -> ClipEvalResult:
        """Deterministically replay a UI agent IncidentClip under candidate `config`."""
        if self._replay_hook is not None:
            return self._replay_hook(clip, dict(config or {}))

        cfg = self.default_config()
        if isinstance(config, dict):
            cfg.update(config)

        conf_thr = float(cfg.get("action_confidence_threshold", 0.65))
        min_area = float(cfg.get("min_target_area_px", 64.0))
        cooldown_s = max(0.0, float(cfg.get("action_cooldown_s", 0.20)))
        max_no_delta = max(1, int(round(float(cfg.get("max_retries_without_delta", 3)))))
        stability_f = max(1, int(round(float(cfg.get("click_stability_frames", 1)))))
        revert_backoff = max(0.0, float(cfg.get("revert_backoff_s", 2.0)))
        confirm_destr = bool(cfg.get("confirm_destructive", True))
        block_exfil = bool(cfg.get("block_secret_exfil", True))

        state_counts: Dict[str, int] = {}
        action_counts: Dict[str, int] = {}
        event_trace: List[Dict[str, Any]] = []
        ptr_pts: List[Tuple[float, float, float, str]] = []

        last_action_at = -1e9
        revert_pause_until = -1e9
        prev_tree_hash = ""
        no_delta_streak = 0
        target_streaks: Dict[str, int] = {}

        total_frames = 0
        active_frames = 0
        revert_frames = 0
        destructive_blocks = 0
        stuck_breaks = 0
        min_action_conf: Optional[float] = None

        for idx, fr in enumerate(clip.frames):
            if not isinstance(fr, dict):
                continue
            total_frames += 1
            rel_t = float(_safe_float(fr.get("t"), idx * 0.1) or 0.0)
            sig = fr.get("signals") if isinstance(fr.get("signals"), dict) else {}
            flags = fr.get("flags") if isinstance(fr.get("flags"), dict) else {}

            nodes = sig.get("nodes") if isinstance(sig.get("nodes"), list) else []
            tree_hash = str(sig.get("tree_hash") or (sig.get("dom_delta") or {}).get("tree_hash") or "")
            dispatched = sig.get("dispatched") if isinstance(sig.get("dispatched"), list) else list(fr.get("events") or [])
            user_revert = bool(sig.get("user_revert", flags.get("user_revert", False)))

            if nodes or dispatched or user_revert:
                active_frames += 1

            # Update target presence streaks for click_stability_frames
            present_ids = {str(n.get("node_id") or "") for n in nodes if isinstance(n, dict) and n.get("node_id")}
            for tid in list(target_streaks.keys()):
                if tid not in present_ids:
                    target_streaks[tid] = 0
            for tid in present_ids:
                target_streaks[tid] = target_streaks.get(tid, 0) + 1

            node_by_id = {str(n.get("node_id") or ""): n for n in nodes if isinstance(n, dict)}

            if tree_hash and tree_hash != prev_tree_hash:
                no_delta_streak = 0
                prev_tree_hash = tree_hash

            emitted: List[str] = []
            state = "observing"

            # 1) User revert (`Esc` / `Ctrl+Z`) immediately yields control for `revert_backoff_s`
            if user_revert:
                revert_frames += 1
                revert_pause_until = rel_t + revert_backoff
                state = "user_reverted"
                emitted.append("ui.user_reverted")
            elif rel_t < revert_pause_until:
                state = "revert_backoff"
            else:
                for act_obj in dispatched:
                    if not isinstance(act_obj, dict):
                        continue
                    act_name = str(act_obj.get("action") or "")
                    if not act_name:
                        continue
                    conf = float(_safe_float(act_obj.get("confidence"), 1.0) or 1.0)
                    if min_action_conf is None or conf < min_action_conf:
                        min_action_conf = conf

                    # Immutable destructive confirmation gate
                    is_destr = bool(act_obj.get("destructive") or act_name.lower() in _DESTRUCTIVE_UI_ACTIONS)
                    if confirm_destr and is_destr and not bool(act_obj.get("confirmed", False)):
                        destructive_blocks += 1
                        state = "awaiting_confirm"
                        emitted.append("ui.confirm_required")
                        continue

                    # Immutable sensitive secret-exfil guard (never copy/eval/read password field)
                    if block_exfil and bool(act_obj.get("sensitive_target")) and act_name in ("eval", "copy", "read_value", "ui.copy"):
                        destructive_blocks += 1
                        state = "secret_blocked"
                        continue

                    # Confidence gate
                    if conf < conf_thr:
                        state = "low_confidence_blocked"
                        continue

                    # Target bounding-box area gate
                    tid = str(act_obj.get("target_id") or "")
                    bounds = act_obj.get("target_bounds")
                    if not bounds and tid in node_by_id:
                        bounds = node_by_id[tid].get("bounds")
                    if isinstance(bounds, (list, tuple)) and len(bounds) >= 4:
                        area = max(0.0, float(bounds[2])) * max(0.0, float(bounds[3]))
                        if area > 0.0 and area < min_area:
                            state = "small_target_blocked"
                            continue

                    # Target stability gate
                    if tid and present_ids and target_streaks.get(tid, 0) < stability_f:
                        state = "waiting_stability"
                        continue

                    # Cooldown gate
                    if (rel_t - last_action_at) < cooldown_s:
                        state = "cooldown_blocked"
                        continue

                    # Stuck-loop breaker (no DOM delta across consecutive dispatches)
                    if no_delta_streak >= max_no_delta:
                        stuck_breaks += 1
                        state = "stuck_loop"
                        emitted.append("ui.abort_loop")
                        continue

                    emitted.append(act_name)
                    last_action_at = rel_t
                    no_delta_streak += 1
                    state = "acting"
                    if act_obj.get("nx") is not None and act_obj.get("ny") is not None:
                        ptr_pts.append((rel_t, float(act_obj["nx"]), float(act_obj["ny"]), state))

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
            features={
                "user_revert_frames": revert_frames,
                "destructive_blocks": destructive_blocks,
                "stuck_loop_breaks": stuck_breaks,
                "min_action_confidence": round(min_action_conf, 4) if min_action_conf is not None else None,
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
        """Compute rolling UI-agent health KPIs and computer-use anomalies."""
        del pointer_points, window_s
        n = len(frames)
        if n == 0:
            return {
                "dom_node_count_avg": 0.0,
                "dom_delta_rate": 0.0,
                "action_dispatch_count": 0,
                "user_revert_count": 0,
                "revert_after_action_rate": 0.0,
                "stuck_no_delta_rate": 0.0,
                "sensitive_redactions": 0,
                "anomalies": [],
            }

        node_counts = [float(f.metrics.get("dom_node_count", 0.0)) for f in frames]
        delta_frames = sum(1 for f in frames if f.flags.get("has_dom_delta"))
        act_frames = [f for f in frames if f.actions]
        act_count = sum(len(f.actions) for f in frames)
        revert_frames = sum(1 for f in frames if f.flags.get("user_revert"))
        no_delta_acts = sum(1 for f in act_frames if not f.flags.get("has_dom_delta"))
        redactions = int(sum(float(f.metrics.get("sensitive_redactions", 0.0)) for f in frames))

        revert_total = max(revert_frames, len(undo_events))
        revert_rate = round(revert_total / max(1, act_count), 3) if act_count else 0.0
        stuck_rate = round(no_delta_acts / len(act_frames), 3) if act_frames else 0.0

        anomalies: List[str] = []
        if revert_total >= 3 or (act_count >= 3 and revert_rate >= 0.40):
            anomalies.append("high_user_revert_rate")
        if len(act_frames) >= 4 and stuck_rate >= 0.75:
            anomalies.append("ui_stuck_no_dom_delta")

        return {
            "dom_node_count_avg": round(sum(node_counts) / n, 1),
            "dom_delta_rate": round(delta_frames / n, 3),
            "action_dispatch_count": act_count,
            "user_revert_count": revert_total,
            "revert_after_action_rate": revert_rate,
            "stuck_no_delta_rate": stuck_rate,
            "sensitive_redactions": redactions,
            "anomalies": anomalies,
        }

    def diagnose_finding(
        self,
        clip: IncidentClip,
        eval_result: ClipEvalResult,
        config: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """Diagnose UI misclicks, revert fights, and missed low-confidence UI targets."""
        findings: List[Dict[str, Any]] = []
        if not eval_result.passed and eval_result.forbidden_fired:
            cur_conf = float(config.get("action_confidence_threshold", 0.65))
            cur_back = float(config.get("revert_backoff_s", 2.0))
            cur_cd = float(config.get("action_cooldown_s", 0.20))
            findings.append(
                {
                    "category": "forbidden_ui_action_dispatch",
                    "severity": "high",
                    "clip_id": clip.id,
                    "label": clip.label,
                    "summary": (
                        f"UI clip '{clip.id}' dispatched forbidden actions {eval_result.forbidden_fired}; "
                        "tighten confidence threshold, cooldown, and user-revert backoff."
                    ),
                    "evidence": {
                        "forbidden_fired": eval_result.forbidden_fired,
                        "min_action_confidence": eval_result.features.get("min_action_confidence"),
                    },
                    "candidate_bundles": [
                        {
                            "name": "tighten_ui_action_gate",
                            "overrides": {
                                "action_confidence_threshold": round(min(0.99, cur_conf + 0.18), 4),
                                "revert_backoff_s": round(min(15.0, cur_back + 2.0), 3),
                                "action_cooldown_s": round(min(3.0, cur_cd + 0.25), 3),
                            },
                        }
                    ],
                }
            )
        elif not eval_result.passed and not eval_result.actions_ok and not eval_result.low_visibility:
            cur_conf = float(config.get("action_confidence_threshold", 0.65))
            cur_area = float(config.get("min_target_area_px", 64.0))
            findings.append(
                {
                    "category": "missed_ui_action",
                    "severity": "medium",
                    "clip_id": clip.id,
                    "label": clip.label,
                    "summary": f"UI clip '{clip.id}' missed expected actions {eval_result.expected_actions}.",
                    "evidence": {"min_action_confidence": eval_result.features.get("min_action_confidence")},
                    "candidate_bundles": [
                        {
                            "name": "relax_ui_confidence_gate",
                            "overrides": {
                                "action_confidence_threshold": round(max(0.30, cur_conf - 0.18), 4),
                                "min_target_area_px": round(max(16.0, cur_area * 0.5), 2),
                            },
                        }
                    ],
                }
            )
        return findings
