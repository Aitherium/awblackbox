"""awblackbox.canary — Atomic Config Snapshots, 180s Canary Regression Watcher & Rollback.

Every config patch applied through `awblackbox` is:
1. Atomically snapshotted into `tune-history.jsonl` with full `previous_config`,
   per-key diff, and SHA-256 hashes before and after.
2. Monitored for 180 seconds by `CanaryWatcher` against baseline live ring KPIs
   (jitter RMS, unknown state rate, undo-after-action spikes, or custom hooks).
3. Automatically rolled back in one call (`rollback()` / `rollback_config()`)
   whenever a live regression occurs, recording an audit rollback entry.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .ring import BlackBoxRing

DEFAULT_CANARY_TTL_S: float = 180.0


def _atomic_write_private(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        try:
            os.chmod(tmp_name, 0o600)
        except OSError:
            pass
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


def _config_sha256(cfg: Dict[str, Any]) -> str:
    raw = json.dumps(cfg, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _deep_merge(base: Dict[str, Any], patch: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def default_config_path() -> Path:
    env = os.environ.get("AWBLACKBOX_CONFIG_PATH", "").strip()
    if env:
        return Path(env).expanduser()
    return Path.home() / ".config" / "awblackbox" / "config.json"


class ConfigStore:
    """Versioned atomic JSON config store backed by append-only `tune-history.jsonl`."""

    def __init__(
        self,
        config_path: Optional[Path] = None,
        *,
        history_path: Optional[Path] = None,
        max_history: int = 50,
    ) -> None:
        self.config_path = Path(config_path).expanduser() if config_path is not None else default_config_path()
        self.history_path = (
            Path(history_path).expanduser()
            if history_path is not None
            else (self.config_path.parent / "tune-history.jsonl")
        )
        self.max_history = max(5, int(max_history))
        self._lock = threading.RLock()
        self._seq = 0

    def load(self) -> Dict[str, Any]:
        with self._lock:
            if not self.config_path.is_file():
                return {}
            try:
                raw = json.loads(self.config_path.read_text(encoding="utf-8"))
                return raw if isinstance(raw, dict) else {}
            except (OSError, ValueError):
                return {}

    def save(self, data: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            content = json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
            _atomic_write_private(self.config_path, content)
            return copy.deepcopy(data)

    def _read_history_raw(self) -> List[Dict[str, Any]]:
        if not self.history_path.is_file():
            return []
        entries: List[Dict[str, Any]] = []
        try:
            for ln in self.history_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    obj = json.loads(ln)
                    if isinstance(obj, dict):
                        entries.append(obj)
                except ValueError:
                    continue
        except OSError:
            return []
        return entries

    def _append_history(self, entry: Dict[str, Any]) -> None:
        existing = self._read_history_raw()
        existing.append(entry)
        kept = existing[-self.max_history :]
        content = "".join(
            json.dumps(e, separators=(",", ":"), ensure_ascii=False) + "\n" for e in kept
        )
        _atomic_write_private(self.history_path, content)

    def list_history(self, limit: int = 20) -> List[Dict[str, Any]]:
        """Return recent tune snapshots, newest first."""
        with self._lock:
            entries = self._read_history_raw()
            entries.reverse()
            return entries[: max(1, int(limit))]

    def snapshot_and_apply(
        self,
        patch: Dict[str, Any],
        *,
        reason: str = "auto_tune",
        source: str = "awblackbox",
        metrics: Optional[Dict[str, Any]] = None,
        section: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Atomically snapshot the previous config into `tune-history.jsonl`, merge `patch`, and save."""
        with self._lock:
            prev_full = self.load()
            prev_target = copy.deepcopy(prev_full.get(section) or {}) if section else copy.deepcopy(prev_full)
            if not isinstance(prev_target, dict):
                prev_target = {}

            if section:
                merged_target = _deep_merge(prev_target, patch)
                next_full = copy.deepcopy(prev_full)
                next_full[section] = merged_target
            else:
                next_full = _deep_merge(prev_full, patch)
                merged_target = next_full

            saved = self.save(next_full)
            new_target = saved.get(section) if section else saved
            if not isinstance(new_target, dict):
                new_target = {}

            changed: Dict[str, Dict[str, Any]] = {}
            for k in sorted(set(prev_target.keys()) | set(new_target.keys())):
                if prev_target.get(k) != new_target.get(k):
                    changed[k] = {"before": prev_target.get(k), "after": new_target.get(k)}

            self._seq += 1
            snap_id = f"snap_{int(time.time() * 1000)}_{self._seq}"
            entry: Dict[str, Any] = {
                "id": snap_id,
                "ts": round(time.time(), 3),
                "kind": "apply",
                "section": section or "",
                "reason": str(reason or "auto_tune")[:80],
                "source": str(source or "awblackbox")[:40],
                "changed": changed,
                "metrics": dict(metrics) if isinstance(metrics, dict) else {},
                "sha256_before": _config_sha256(prev_target),
                "sha256_after": _config_sha256(new_target),
                "previous_config": prev_target,
                "applied_patch": {k: new_target.get(k) for k in changed},
            }
            self._append_history(entry)
            return saved, entry

    def rollback(
        self,
        snapshot_id: Optional[str] = None,
        *,
        reason: str = "rollback",
    ) -> Dict[str, Any]:
        """One-call rollback to the config state captured before `snapshot_id` (or latest apply snapshot)."""
        with self._lock:
            hist = self.list_history(limit=self.max_history)
            target: Optional[Dict[str, Any]] = None
            want = str(snapshot_id or "").strip()
            if want:
                for h in hist:
                    if str(h.get("id") or "") == want:
                        target = h
                        break
            else:
                for h in hist:
                    if h.get("kind") != "rollback" and isinstance(h.get("previous_config"), dict):
                        target = h
                        break

            if target is None or not isinstance(target.get("previous_config"), dict):
                return {
                    "ok": False,
                    "error": (
                        f"snapshot {want!r} not found"
                        if want
                        else "no tune snapshot available to roll back"
                    ),
                }

            section = str(target.get("section") or "")
            prev_full = self.load()
            cur_target = dict(prev_full.get(section) or {}) if section else dict(prev_full)
            restored = copy.deepcopy(target["previous_config"])

            if section:
                next_full = copy.deepcopy(prev_full)
                next_full[section] = restored
            else:
                next_full = restored
            saved = self.save(next_full)

            reverted: Dict[str, Dict[str, Any]] = {}
            for k in sorted(set(cur_target.keys()) | set(restored.keys())):
                if cur_target.get(k) != restored.get(k):
                    reverted[k] = {"before": cur_target.get(k), "after": restored.get(k)}

            self._seq += 1
            rb_entry = {
                "id": f"rb_{int(time.time() * 1000)}_{self._seq}",
                "ts": round(time.time(), 3),
                "kind": "rollback",
                "section": section,
                "reason": str(reason or "rollback")[:80],
                "source": "rollback",
                "rolled_back_snapshot": str(target.get("id") or ""),
                "changed": reverted,
                "sha256_before": _config_sha256(cur_target),
                "sha256_after": _config_sha256(restored),
                "previous_config": cur_target,
            }
            self._append_history(rb_entry)
            return {
                "ok": True,
                "rollback_id": rb_entry["id"],
                "rolled_back_snapshot": str(target.get("id") or ""),
                "reverted": reverted,
                "config": saved,
            }


class CanaryWatcher:
    """180-second live post-tune canary regression watcher with automatic rollback."""

    def __init__(
        self,
        store: ConfigStore,
        ring: Optional[BlackBoxRing] = None,
        *,
        ttl_s: float = DEFAULT_CANARY_TTL_S,
        min_frames: int = 30,
        on_rollback: Optional[Callable[[Dict[str, Any]], None]] = None,
        custom_regression_check: Optional[Callable[[Dict[str, Any], Dict[str, Any]], List[str]]] = None,
    ) -> None:
        self.store = store
        self.ring = ring
        self.default_ttl_s = max(5.0, float(ttl_s))
        self.min_frames = max(1, int(min_frames))
        self._on_rollback = on_rollback
        self._custom_check = custom_regression_check
        self._lock = threading.RLock()
        self._watch: Optional[Dict[str, Any]] = None

    def arm(
        self,
        snapshot_id: str,
        baseline_kpis: Optional[Dict[str, Any]] = None,
        *,
        ttl_s: Optional[float] = None,
        reason: str = "auto_tune",
        now_m: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Start the canary window watching live KPIs against `baseline_kpis`."""
        t_m = float(now_m) if now_m is not None else time.monotonic()
        eff_ttl = max(5.0, float(ttl_s if ttl_s is not None else self.default_ttl_s))
        base = (
            dict(baseline_kpis)
            if isinstance(baseline_kpis, dict)
            else (self.ring.health_kpis() if self.ring is not None else {})
        )
        with self._lock:
            self._watch = {
                "active": True,
                "snapshot_id": str(snapshot_id or ""),
                "reason": str(reason or "auto_tune"),
                "ttl_s": eff_ttl,
                "armed_at": t_m,
                "expires_at": t_m + eff_ttl,
                "baseline_jitter_rms": float(base.get("jitter_rms", base.get("cursor_jitter_rms", 0.0)) or 0.0),
                "baseline_unknown_rate": float(base.get("unknown_rate", base.get("unknown_pose_rate", 0.0)) or 0.0),
                "baseline_undo_count": int(base.get("undo_after_action_count", base.get("undo_after_gesture_count", 0)) or 0),
                "baseline_safety_rate": float(base.get("safety_pause_rate", base.get("face_touch_rate", 0.0)) or 0.0),
            }
            return dict(self._watch)

    def clear(self) -> None:
        with self._lock:
            self._watch = None

    def status(self, *, now_m: Optional[float] = None) -> Dict[str, Any]:
        return self.check(auto_rollback=False, now_m=now_m)

    def check(
        self,
        *,
        kpis: Optional[Dict[str, Any]] = None,
        auto_rollback: bool = True,
        now_m: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Evaluate canary window health; auto-rollback immediately on live regression."""
        with self._lock:
            cw = dict(self._watch) if isinstance(self._watch, dict) else None
        if not cw or not cw.get("active"):
            return {"active": False, "regressed": False, "rolled_back": False}

        t_m = float(now_m) if now_m is not None else time.monotonic()
        rem = max(0.0, float(cw.get("expires_at", 0.0)) - t_m)
        if rem <= 0.0:
            self.clear()
            return {
                "active": False,
                "regressed": False,
                "rolled_back": False,
                "expired": True,
                "promoted": True,
                "snapshot_id": str(cw.get("snapshot_id") or ""),
            }

        live = (
            dict(kpis)
            if isinstance(kpis, dict)
            else (self.ring.health_kpis() if self.ring is not None else {})
        )
        frames_seen = int(live.get("flight_ring_frames", 0) or 0)
        cur_jit = float(live.get("jitter_rms", live.get("cursor_jitter_rms", 0.0)) or 0.0)
        base_jit = max(0.004, float(cw.get("baseline_jitter_rms", 0.0)))
        cur_unk = float(live.get("unknown_rate", live.get("unknown_pose_rate", 0.0)) or 0.0)
        base_unk = max(0.15, float(cw.get("baseline_unknown_rate", 0.0)))
        cur_undo = int(live.get("undo_after_action_count", live.get("undo_after_gesture_count", 0)) or 0)
        base_undo = int(cw.get("baseline_undo_count", 0))

        reasons: List[str] = []
        if frames_seen >= self.min_frames or kpis is not None:
            if cur_jit > max(0.018, base_jit * 2.2):
                reasons.append(f"jitter_spike ({cur_jit:.4f} vs baseline {base_jit:.4f})")
            if cur_unk > min(0.85, base_unk + 0.35):
                reasons.append(f"unknown_rate_spike ({cur_unk:.2f} vs baseline {base_unk:.2f})")
            if cur_undo >= max(3, base_undo + 3):
                reasons.append(f"undo_after_action_spike ({cur_undo} vs baseline {base_undo})")
            if self._custom_check is not None:
                try:
                    extra = self._custom_check(cw, live) or []
                    reasons.extend(str(r) for r in extra if r)
                except Exception:
                    pass

        if reasons and auto_rollback:
            snap_id = str(cw.get("snapshot_id") or "")
            rb = self.store.rollback(
                snapshot_id=snap_id or None,
                reason=f"canary_auto_rollback: {'; '.join(reasons)[:60]}",
            )
            self.clear()
            if self._on_rollback is not None:
                try:
                    self._on_rollback(rb)
                except Exception:
                    pass
            return {
                "active": False,
                "snapshot_id": snap_id,
                "reason": str(cw.get("reason") or ""),
                "remaining_s": round(rem, 1),
                "regressed": True,
                "rolled_back": bool(rb.get("ok")),
                "regression_reasons": reasons,
                "rollback_result": rb,
            }

        return {
            "active": True,
            "snapshot_id": str(cw.get("snapshot_id") or ""),
            "reason": str(cw.get("reason") or ""),
            "ttl_s": float(cw.get("ttl_s", self.default_ttl_s)),
            "remaining_s": round(rem, 1),
            "regressed": bool(reasons),
            "rolled_back": False,
            "regression_reasons": reasons,
        }


def apply_patch_with_canary(
    store: ConfigStore,
    patch: Dict[str, Any],
    *,
    watcher: Optional[CanaryWatcher] = None,
    baseline_kpis: Optional[Dict[str, Any]] = None,
    reason: str = "auto_tune",
    source: str = "awblackbox",
    metrics: Optional[Dict[str, Any]] = None,
    section: Optional[str] = None,
    ttl_s: float = DEFAULT_CANARY_TTL_S,
    now_m: Optional[float] = None,
) -> Dict[str, Any]:
    """Snapshot previous config, apply `patch` atomically, and arm the 180s canary watcher."""
    saved, snap = store.snapshot_and_apply(
        patch,
        reason=reason,
        source=source,
        metrics=metrics,
        section=section,
    )
    canary_state: Dict[str, Any] = {"active": False}
    if watcher is not None:
        canary_state = watcher.arm(
            snap["id"],
            baseline_kpis=baseline_kpis,
            ttl_s=ttl_s,
            reason=reason,
            now_m=now_m,
        )
    return {
        "ok": True,
        "applied": True,
        "snapshot_id": snap["id"],
        "changed": snap["changed"],
        "config": saved,
        "canary": canary_state,
    }


def rollback_config(
    store: ConfigStore,
    *,
    snapshot_id: Optional[str] = None,
    watcher: Optional[CanaryWatcher] = None,
    reason: str = "rollback",
) -> Dict[str, Any]:
    """One-call rollback helper that reverts config and disarms any active canary."""
    res = store.rollback(snapshot_id=snapshot_id, reason=reason)
    if watcher is not None and res.get("ok"):
        watcher.clear()
    return res
