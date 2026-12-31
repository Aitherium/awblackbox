"""`awblackbox mcp` — Zero-dependency stdlib stdio JSON-RPC 2.0 MCP server.

    {"mcpServers": {"awblackbox": {"command": "awblackbox", "args": ["mcp"]}}}

Exposes 7 tools over newline-delimited JSON-RPC 2.0:
  - blackbox_diagnostics
  - blackbox_incident_capture
  - blackbox_eval_patch
  - blackbox_diagnose
  - blackbox_apply
  - blackbox_rollback
  - blackbox_verify_receipt
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from . import __version__
from .canary import (
    DEFAULT_CANARY_TTL_S,
    CanaryWatcher,
    ConfigStore,
    apply_patch_with_canary,
    rollback_config,
)
from .receipts import ReceiptError, load_receipt, signing_backend_info, verify_receipt
from .replay import (
    IncidentLibrary,
    auto_tune,
    diagnose_clips,
    evaluate_patch,
    resolve_adapter,
    sanitize_patch_detailed,
)
from .ring import BlackBoxRing

SUPPORTED_PROTOCOLS = ("2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25")


class ToolError(Exception):
    """Expected tool refusal surfaced cleanly as MCP `isError=true`."""


def _tools() -> List[Dict[str, Any]]:
    return [
        {
            "name": "blackbox_diagnostics",
            "description": (
                "Inspect live zero-video Flight-Recorder ring KPIs (jitter RMS, reversals/s, "
                "unknown rate, stuck-standby rate, undo-after-action count, active anomalies), "
                "canary regression watcher state, incident library count, signing backends, and "
                "recent tune history."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "window_s": {"type": "number", "default": 15.0},
                    "clips_dir": {"type": "string", "default": ""},
                    "config_path": {"type": "string", "default": ""},
                    "history_limit": {"type": "integer", "default": 10},
                },
            },
            "annotations": {"readOnlyHint": True},
        },
        {
            "name": "blackbox_incident_capture",
            "description": (
                "Freeze the last N seconds of zero-video telemetry from the bounded RAM ring "
                "into a deterministic IncidentClip (optionally saved to disk with an Ed25519 "
                "or SHA-256 flight receipt and automatic root-cause diagnosis)."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "kind": {
                        "type": "string",
                        "enum": ["false_positive", "missed", "jitter", "safety", "face_touch", "custom"],
                        "default": "false_positive",
                    },
                    "expected_label": {"type": "string", "default": ""},
                    "window_s": {"type": "number", "default": 10.0},
                    "notes": {"type": "string", "default": ""},
                    "expected_states": {"type": "array", "items": {"type": "string"}},
                    "expected_actions": {"type": "array", "items": {"type": "string"}},
                    "forbidden_actions": {"type": "array", "items": {"type": "string"}},
                    "save": {"type": "boolean", "default": True},
                    "library_dir": {"type": "string", "default": ""},
                    "sign_key": {"type": "string", "default": ""},
                    "auto_diagnose": {"type": "boolean", "default": False},
                },
            },
        },
        {
            "name": "blackbox_eval_patch",
            "description": (
                "Deterministically shadow-replay candidate config `overrides` against recorded "
                "incident clips WITHOUT mutating live config. Returns before/after metrics, "
                "regressions, new forbidden actions, and hard zero-regression `safe_to_apply` verdict."
            ),
            "inputSchema": {
                "type": "object",
                "required": ["overrides"],
                "properties": {
                    "overrides": {
                        "type": "object",
                        "description": "Candidate config key/value overrides to evaluate",
                    },
                    "base_config": {
                        "type": "object",
                        "description": "Optional baseline config dict (defaults to active config file)",
                    },
                    "clips": {
                        "type": "array",
                        "description": "Optional inline list of IncidentClip dicts (overrides clips_dir)",
                    },
                    "clips_dir": {"type": "string", "default": ""},
                    "label": {"type": "string", "default": ""},
                    "adapter": {"type": "string", "default": ""},
                    "sanitize": {"type": "boolean", "default": False},
                },
            },
            "annotations": {"readOnlyHint": True},
        },
        {
            "name": "blackbox_diagnose",
            "description": (
                "Run structured root-cause diagnosis across incident clips and live KPIs, "
                "optionally querying sovereign AI patch synthesis (`aitherzeal-35b` / `awsh-agent`) "
                "or running zero-regression auto-tune, and emitting a ready-to-paste pytest "
                "`code_level_escalation` reproducer when no threshold patch fixes the incident."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "clips": {"type": "array", "description": "Optional inline IncidentClip list"},
                    "clips_dir": {"type": "string", "default": ""},
                    "base_config": {"type": "object"},
                    "incident_id": {"type": "string", "default": ""},
                    "label": {"type": "string", "default": ""},
                    "adapter": {"type": "string", "default": ""},
                    "run_autotune": {"type": "boolean", "default": False},
                    "use_ai": {"type": "boolean", "default": False},
                    "time_budget_s": {"type": "number", "default": 5.0},
                    "router_url": {"type": "string", "default": ""},
                    "agent_url": {"type": "string", "default": "http://127.0.0.1:10001"},
                },
            },
        },
        {
            "name": "blackbox_apply",
            "description": (
                "Safely apply candidate config `overrides`: sanitizes against safety bounds, "
                "runs shadow-replay zero-regression gate (`shadow_verify=true`), writes an atomic "
                "snapshot to `tune-history.jsonl`, updates config, and arms the 180s live canary watcher."
            ),
            "inputSchema": {
                "type": "object",
                "required": ["overrides"],
                "properties": {
                    "overrides": {"type": "object", "description": "Config overrides to apply"},
                    "config_path": {"type": "string", "default": ""},
                    "clips_dir": {"type": "string", "default": ""},
                    "clips": {"type": "array"},
                    "adapter": {"type": "string", "default": ""},
                    "reason": {"type": "string", "default": "mcp_tune"},
                    "source": {"type": "string", "default": "awblackbox_mcp"},
                    "shadow_verify": {"type": "boolean", "default": True},
                    "sanitize": {"type": "boolean", "default": True},
                    "force": {"type": "boolean", "default": False},
                    "canary_ttl_s": {"type": "number", "default": DEFAULT_CANARY_TTL_S},
                },
            },
        },
        {
            "name": "blackbox_rollback",
            "description": (
                "Instantly revert config to the previous tune snapshot (or a specific snapshot_id) "
                "from `tune-history.jsonl` and disarm any active canary watcher."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "snapshot_id": {"type": "string", "default": ""},
                    "config_path": {"type": "string", "default": ""},
                    "reason": {"type": "string", "default": "mcp_rollback"},
                },
            },
        },
        {
            "name": "blackbox_verify_receipt",
            "description": (
                "Verify a FlightReceipt's schema, zero-media purity, canonical SHA-256 content "
                "digest, and Ed25519 signature (with optional trusted publisher `expect_key`)."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "receipt": {
                        "type": "object",
                        "description": "Inline FlightReceipt JSON object",
                    },
                    "receipt_path": {
                        "type": "string",
                        "description": "Path to a FlightReceipt JSON file on disk",
                    },
                    "expect_key": {"type": "string", "default": ""},
                    "require_signed": {"type": "boolean", "default": False},
                },
            },
            "annotations": {"readOnlyHint": True},
        },
    ]


class BlackBoxMcp:
    """Testable stdio MCP dispatcher for awblackbox."""

    def __init__(
        self,
        *,
        ring: Optional[BlackBoxRing] = None,
        store: Optional[ConfigStore] = None,
        library: Optional[IncidentLibrary] = None,
        watcher: Optional[CanaryWatcher] = None,
        adapter: Optional[str] = None,
    ) -> None:
        adp = resolve_adapter(adapter) if adapter else None
        self.ring = ring if ring is not None else BlackBoxRing(adapter=adp)
        self.store = store if store is not None else ConfigStore()
        self.library = library if library is not None else IncidentLibrary()
        self.watcher = (
            watcher if watcher is not None else CanaryWatcher(self.store, ring=self.ring)
        )

    def _store_for(self, args: Dict[str, Any]) -> ConfigStore:
        raw = str(args.get("config_path") or "").strip()
        return ConfigStore(Path(raw)) if raw else self.store

    def _library_for(self, args: Dict[str, Any]) -> IncidentLibrary:
        raw = str(args.get("clips_dir") or args.get("library_dir") or "").strip()
        return IncidentLibrary(Path(raw)) if raw else self.library

    def _clips_for(self, args: Dict[str, Any]) -> List[Any]:
        inline = args.get("clips")
        if isinstance(inline, list):
            return list(inline)
        lib = self._library_for(args)
        return lib.load_all(
            label=str(args.get("label") or ""),
            adapter=str(args.get("adapter") or ""),
        )

    def blackbox_diagnostics(self, args: Dict[str, Any]) -> Dict[str, Any]:
        win_s = float(args.get("window_s", 15.0))
        lim = int(args.get("history_limit", 10))
        store = self._store_for(args)
        lib = self._library_for(args)
        return {
            "ok": True,
            "version": __version__,
            "kpis": self.ring.health_kpis(window_s=win_s),
            "canary": self.watcher.status(),
            "library_dir": str(lib.root),
            "library_clips": len(lib.list_clips()),
            "config_path": str(store.config_path),
            "active_config": store.load(),
            "tune_history": store.list_history(limit=lim),
            "signing": signing_backend_info(),
        }

    def blackbox_incident_capture(self, args: Dict[str, Any]) -> Dict[str, Any]:
        lib_dir_raw = str(args.get("library_dir") or "").strip()
        lib_dir = Path(lib_dir_raw) if lib_dir_raw else self.library.root
        key_raw = str(args.get("sign_key") or "").strip()
        sign_key = Path(key_raw) if key_raw else None
        res = self.ring.capture_incident(
            kind=str(args.get("kind") or "false_positive"),
            expected_label=str(args.get("expected_label") or ""),
            window_s=float(args.get("window_s", 10.0)),
            notes=str(args.get("notes") or ""),
            expected_states=args.get("expected_states"),
            expected_actions=args.get("expected_actions"),
            forbidden_actions=args.get("forbidden_actions"),
            active_config=self.store.load(),
            save=bool(args.get("save", True)),
            library_dir=lib_dir,
            sign_key=sign_key,
        )
        if res.get("ok") and bool(args.get("auto_diagnose", False)):
            clips = IncidentLibrary(lib_dir).load_all()
            res["diagnosis"] = diagnose_clips(
                clips,
                self.store.load(),
                adapter=self.ring.adapter,
                incident_clip=res.get("clip"),
                live_kpis=self.ring.health_kpis(),
                library_dir=lib_dir,
            )
        return res

    def blackbox_eval_patch(self, args: Dict[str, Any]) -> Dict[str, Any]:
        overrides = args.get("overrides")
        if not isinstance(overrides, dict):
            raise ToolError("overrides must be a JSON object")
        clips = self._clips_for(args)
        base_cfg = args.get("base_config")
        if not isinstance(base_cfg, dict):
            base_cfg = self.store.load()
        adp_name = str(args.get("adapter") or "").strip() or None
        res = evaluate_patch(
            clips,
            base_cfg,
            overrides,
            adapter=adp_name,
            sanitize=bool(args.get("sanitize", False)),
        )
        res.pop("clips_before", None)
        res.pop("clips_after", None)
        return res

    def blackbox_diagnose(self, args: Dict[str, Any]) -> Dict[str, Any]:
        clips = self._clips_for(args)
        lib = self._library_for(args)
        base_cfg = args.get("base_config")
        if not isinstance(base_cfg, dict):
            base_cfg = self.store.load()
        adp_name = str(args.get("adapter") or "").strip() or None
        inc_id = str(args.get("incident_id") or "").strip()
        inc_clip = lib.load_clip(inc_id) if inc_id else None
        if inc_id and inc_clip is None:
            raise ToolError(f"incident_id {inc_id!r} not found in {lib.root}")
        use_ai = bool(args.get("use_ai", False))
        router_url = str(args.get("router_url") or "").strip() or None
        agent_url = str(args.get("agent_url") or "http://127.0.0.1:10001")
        if bool(args.get("run_autotune", False)):
            return auto_tune(
                clips,
                base_cfg,
                adapter=adp_name,
                incident_clip=inc_clip,
                live_kpis=self.ring.health_kpis(),
                use_ai=use_ai,
                time_budget_s=float(args.get("time_budget_s", 5.0)),
                router_url=router_url,
                agent_url=agent_url,
                library_dir=lib.root,
            )
        return diagnose_clips(
            clips,
            base_cfg,
            adapter=adp_name,
            incident_clip=inc_clip,
            live_kpis=self.ring.health_kpis(),
            use_ai=use_ai,
            router_url=router_url,
            agent_url=agent_url,
            library_dir=lib.root,
        )

    def blackbox_apply(self, args: Dict[str, Any]) -> Dict[str, Any]:
        overrides = args.get("overrides")
        if not isinstance(overrides, dict) or not overrides:
            raise ToolError("overrides must be a non-empty JSON object")
        store = self._store_for(args)
        base_cfg = store.load()
        adp = resolve_adapter(str(args.get("adapter") or "").strip() or self.ring.adapter)

        stripped_keys: List[str] = []
        clean_overrides = dict(overrides)
        if bool(args.get("sanitize", True)):
            san = sanitize_patch_detailed(overrides, adp.patch_bounds(), base_config=base_cfg or None)
            clean_overrides = san["sanitized"]
            stripped_keys = san["stripped"]
            if not clean_overrides:
                return {
                    "ok": False,
                    "applied": False,
                    "blocked_by_sanitizer": True,
                    "stripped_keys": stripped_keys,
                    "error": "all proposed keys were stripped by safety sanitizer",
                }

        shadow_eval: Optional[Dict[str, Any]] = None
        if bool(args.get("shadow_verify", True)) and not bool(args.get("force", False)):
            clips = self._clips_for(args)
            if clips:
                shadow_eval = evaluate_patch(clips, base_cfg, clean_overrides, adapter=adp)
                shadow_eval.pop("clips_before", None)
                shadow_eval.pop("clips_after", None)
                if not shadow_eval.get("safe_to_apply", False):
                    return {
                        "ok": False,
                        "applied": False,
                        "blocked_by_shadow_gate": True,
                        "stripped_keys": stripped_keys,
                        "error": str(shadow_eval.get("verdict_reason") or "shadow gate rejected patch"),
                        "shadow_eval": shadow_eval,
                    }

        watcher = self.watcher if store is self.store else CanaryWatcher(store, ring=self.ring)
        applied = apply_patch_with_canary(
            store,
            clean_overrides,
            watcher=watcher,
            baseline_kpis=self.ring.health_kpis(),
            reason=str(args.get("reason") or "mcp_tune"),
            source=str(args.get("source") or "awblackbox_mcp"),
            metrics=shadow_eval.get("after") if isinstance(shadow_eval, dict) else None,
            ttl_s=float(args.get("canary_ttl_s", DEFAULT_CANARY_TTL_S)),
        )
        applied["stripped_keys"] = stripped_keys
        applied["shadow_eval"] = shadow_eval
        return applied

    def blackbox_rollback(self, args: Dict[str, Any]) -> Dict[str, Any]:
        store = self._store_for(args)
        watcher = self.watcher if store is self.store else None
        return rollback_config(
            store,
            snapshot_id=str(args.get("snapshot_id") or "").strip() or None,
            watcher=watcher,
            reason=str(args.get("reason") or "mcp_rollback"),
        )

    def blackbox_verify_receipt(self, args: Dict[str, Any]) -> Dict[str, Any]:
        rcpt_obj = args.get("receipt")
        rcpt_path = str(args.get("receipt_path") or "").strip()
        if rcpt_obj is None and not rcpt_path:
            raise ToolError("provide either `receipt` (JSON object) or `receipt_path`")
        if rcpt_obj is None:
            try:
                rcpt_obj = load_receipt(Path(rcpt_path))
            except ReceiptError as exc:
                raise ToolError(str(exc)) from exc
        expect_key = str(args.get("expect_key") or "").strip() or None
        return verify_receipt(
            rcpt_obj,
            expect_key=expect_key,
            require_signed=bool(args.get("require_signed", False)),
        )

    def call(self, name: str, args: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        fn: Optional[Callable[[Dict[str, Any]], Any]] = {
            "blackbox_diagnostics": self.blackbox_diagnostics,
            "blackbox_incident_capture": self.blackbox_incident_capture,
            "blackbox_eval_patch": self.blackbox_eval_patch,
            "blackbox_diagnose": self.blackbox_diagnose,
            "blackbox_apply": self.blackbox_apply,
            "blackbox_rollback": self.blackbox_rollback,
            "blackbox_verify_receipt": self.blackbox_verify_receipt,
        }.get(name)
        if fn is None:
            return _text_result(f"unknown tool {name!r}", error=True)
        try:
            out = fn(dict(args or {}))
        except ToolError as exc:
            return _text_result(str(exc), error=True)
        except Exception as exc:
            return _text_result(f"{type(exc).__name__}: {exc}", error=True)
        return _text_result(json.dumps(out, ensure_ascii=False, indent=1))


def _text_result(text: str, error: bool = False) -> Dict[str, Any]:
    return {"content": [{"type": "text", "text": text}], "isError": error}


def handle(srv: BlackBoxMcp, msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    mid = msg.get("id")
    method = msg.get("method")
    if mid is None:
        return None
    raw_params = msg.get("params")
    if raw_params is None:
        params: Dict[str, Any] = {}
    elif isinstance(raw_params, dict):
        params = raw_params
    else:
        return {
            "jsonrpc": "2.0",
            "id": mid,
            "error": {"code": -32602, "message": "invalid params: expected object"},
        }

    def ok(result: Dict[str, Any]) -> Dict[str, Any]:
        return {"jsonrpc": "2.0", "id": mid, "result": result}

    if method == "initialize":
        asked = params.get("protocolVersion")
        ver = asked if asked in SUPPORTED_PROTOCOLS else SUPPORTED_PROTOCOLS[-1]
        return ok(
            {
                "protocolVersion": ver,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "awblackbox", "version": __version__},
                "instructions": (
                    "Zero-Video Perception Flight Recorder & Shadow-Replay Self-Tuner. "
                    "Inspect live ring KPIs with blackbox_diagnostics, freeze incidents with "
                    "blackbox_incident_capture, gate patches with blackbox_eval_patch, diagnose "
                    "or escalate with blackbox_diagnose, apply with 180s canary via blackbox_apply, "
                    "revert via blackbox_rollback, and verify Ed25519 receipts via blackbox_verify_receipt."
                ),
            }
        )
    if method == "ping":
        return ok({})
    if method == "tools/list":
        return ok({"tools": _tools()})
    if method == "tools/call":
        raw_args = params.get("arguments")
        if raw_args is not None and not isinstance(raw_args, dict):
            return ok(_text_result("tool arguments must be a JSON object", error=True))
        return ok(srv.call(str(params.get("name")), raw_args))
    return {
        "jsonrpc": "2.0",
        "id": mid,
        "error": {"code": -32601, "message": f"method not found: {method}"},
    }


def serve(srv: BlackBoxMcp, stdin: Any = None, stdout: Any = None) -> int:
    inp = stdin if stdin is not None else sys.stdin.buffer
    out = stdout if stdout is not None else sys.stdout.buffer
    for raw in inp:
        line = raw.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            resp: Optional[Dict[str, Any]] = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": "parse error"},
            }
        else:
            if isinstance(msg, list):
                if not msg:
                    resp = {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32600, "message": "invalid request"},
                    }
                else:
                    replies = []
                    for m in msg:
                        if not isinstance(m, dict):
                            replies.append({
                                "jsonrpc": "2.0",
                                "id": None,
                                "error": {"code": -32600, "message": "invalid request"},
                            })
                            continue
                        try:
                            r = handle(srv, m)
                        except Exception as exc:
                            r = {
                                "jsonrpc": "2.0",
                                "id": m.get("id"),
                                "error": {
                                    "code": -32603,
                                    "message": f"internal error: {type(exc).__name__}",
                                },
                            }
                        if r is not None:
                            replies.append(r)
                    if replies:
                        out.write(json.dumps(replies, ensure_ascii=False).encode("utf-8") + b"\n")
                        out.flush()
                    continue
            elif isinstance(msg, dict):
                try:
                    resp = handle(srv, msg)
                except Exception as exc:
                    resp = {
                        "jsonrpc": "2.0",
                        "id": msg.get("id"),
                        "error": {
                            "code": -32603,
                            "message": f"internal error: {type(exc).__name__}",
                        },
                    }
            else:
                resp = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32600, "message": "invalid request"},
                }
        if resp is not None:
            out.write(json.dumps(resp, ensure_ascii=False).encode("utf-8") + b"\n")
            out.flush()
    return 0


def main(
    *,
    clips_dir: Optional[Path] = None,
    config_path: Optional[Path] = None,
    adapter: Optional[str] = None,
) -> int:
    try:
        srv = BlackBoxMcp(
            store=ConfigStore(config_path) if config_path else None,
            library=IncidentLibrary(clips_dir) if clips_dir else None,
            adapter=adapter,
        )
        return serve(srv)
    except KeyboardInterrupt:
        return 130
