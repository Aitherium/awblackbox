"""`awblackbox` CLI — Zero-Video Perception Flight Recorder & Shadow-Replay CI Gate.

Commands:
  awblackbox status    Inspect adapters, library, config history & signing backends
  awblackbox capture   Freeze telemetry frames into a zero-media IncidentClip (+ optional receipt)
  awblackbox replay    Shadow-replay clips against base/candidate config or run diagnosis/auto-tune
  awblackbox ci-gate   Fail-closed shadow-replay CI gate (exit 0 pass, 1 regression, 2 unjudged)
  awblackbox verify    Verify a FlightReceipt's SHA-256 digest, zero-media purity & Ed25519 sig
  awblackbox keygen    Generate a new Ed25519 signing keypair
  awblackbox mcp       Run the zero-dependency stdio JSON-RPC 2.0 MCP server
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import __version__
from .canary import CanaryWatcher, ConfigStore, apply_patch_with_canary
from .mcp_server import main as mcp_main
from .receipts import (
    RECEIPT_SCHEMA_VERSION,
    ReceiptError,
    create_receipt,
    generate_ed25519_keypair,
    load_receipt,
    signing_backend_info,
    verify_receipt,
    write_receipt,
)
from .replay import (
    IncidentLibrary,
    auto_tune,
    diagnose_clips,
    evaluate_patch,
    resolve_adapter,
    sanitize_patch,
)
from .ring import BlackBoxRing, IncidentClip, find_media_violations


def _emit(payload: Any, *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False))
    elif isinstance(payload, dict):
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(str(payload))


def _load_json_arg(raw: Optional[str], *, label: str) -> Dict[str, Any]:
    if not raw:
        return {}
    text = str(raw).strip()
    if text.startswith("{"):
        try:
            obj = json.loads(text)
        except ValueError as exc:
            raise ValueError(f"invalid inline JSON for {label}: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"{label} JSON must be an object")
        return obj
    p = Path(text).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"{label} file not found: {p}")
    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot read {label} JSON at {p}: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError(f"{label} at {p} must contain a JSON object")
    return obj


def _discover_available_adapters() -> List[str]:
    names = ["generic"]
    try:
        from . import adapters as _adapters_pkg

        lister = getattr(_adapters_pkg, "list_adapters", None)
        if callable(lister):
            for item in lister():
                n = str(item)
                if n and n not in names:
                    names.append(n)
    except Exception:
        pass
    return sorted(names)


def _load_clips_and_verify_receipts(
    clips_path: Path,
    *,
    expect_key: Optional[str] = None,
    require_signed: bool = False,
) -> Tuple[List[IncidentClip], List[Dict[str, Any]], List[str]]:
    """Load clips from a file or directory, verifying embedded or sidecar FlightReceipts."""
    target = Path(clips_path).expanduser()
    if not target.exists():
        raise FileNotFoundError(f"clips path does not exist: {target}")

    files: List[Path]
    if target.is_file():
        files = [target]
    else:
        files = sorted(
            p for p in target.glob("*.json") if not p.name.endswith(".receipt.json")
        )
        # If directory contains ONLY standalone `.receipt.json` files (self-contained receipts), load those
        if not files:
            files = sorted(target.glob("*.receipt.json"))

    clips: List[IncidentClip] = []
    receipt_checks: List[Dict[str, Any]] = []
    receipt_errors: List[str] = []

    for fp in files:
        raw = json.loads(fp.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            receipt_errors.append(f"{fp.name}: JSON root is not an object")
            continue

        is_wrapped_receipt = raw.get("schema_version") == RECEIPT_SCHEMA_VERSION
        sidecar = fp.with_suffix(".receipt.json") if not fp.name.endswith(".receipt.json") else None

        if is_wrapped_receipt:
            vres = verify_receipt(
                raw,
                expect_key=expect_key,
                require_signed=require_signed,
            )
            receipt_checks.append({"file": fp.name, **vres})
            if not vres["ok"]:
                receipt_errors.append(f"{fp.name}: {'; '.join(vres.get('errors') or ['receipt invalid'])}")
            payload = raw.get("payload")
            if isinstance(payload, dict):
                clips.append(IncidentClip.from_dict(payload))
            continue

        if sidecar is not None and sidecar.is_file():
            try:
                rcpt = load_receipt(sidecar)
                vres = verify_receipt(
                    rcpt,
                    expect_key=expect_key,
                    require_signed=require_signed,
                    external_payload=raw,
                )
            except ReceiptError as exc:
                vres = {"ok": False, "errors": [str(exc)]}
            receipt_checks.append({"file": sidecar.name, **vres})
            if not vres["ok"]:
                receipt_errors.append(
                    f"{sidecar.name}: {'; '.join(vres.get('errors') or ['receipt invalid'])}"
                )
        elif require_signed or expect_key is not None:
            receipt_errors.append(
                f"{fp.name}: missing signed receipt sidecar ({fp.with_suffix('.receipt.json').name})"
            )

        media_bad = find_media_violations(raw)
        if media_bad:
            receipt_errors.append(f"{fp.name}: zero-media violation ({media_bad[0]})")

        clips.append(IncidentClip.from_dict(raw))

    return clips, receipt_checks, receipt_errors


def _cmd_status(args: argparse.Namespace) -> int:
    lib = IncidentLibrary(Path(args.clips)) if args.clips else IncidentLibrary()
    store = ConfigStore(Path(args.config)) if args.config else ConfigStore()
    payload = {
        "ok": True,
        "package": "awblackbox",
        "version": __version__,
        "adapters": _discover_available_adapters(),
        "library_dir": str(lib.root),
        "library_clips": len(lib.list_clips()),
        "config_path": str(store.config_path),
        "config_exists": store.config_path.is_file(),
        "tune_history_count": len(store.list_history(limit=50)),
        "signing": signing_backend_info(),
    }
    _emit(payload, as_json=bool(args.json))
    return 0


def _cmd_capture(args: argparse.Namespace) -> int:
    adp = resolve_adapter(args.adapter)
    ring = BlackBoxRing(adapter=adp)

    raw_text = ""
    if args.input and args.input != "-":
        p = Path(args.input).expanduser()
        if not p.is_file():
            _emit({"ok": False, "error": f"input file not found: {p}"}, as_json=bool(args.json))
            return 2
        raw_text = p.read_text(encoding="utf-8")
    else:
        raw_text = sys.stdin.read()

    raw_text = raw_text.strip()
    if not raw_text:
        _emit({"ok": False, "error": "no frame records provided on --input / stdin"}, as_json=bool(args.json))
        return 2

    items: List[Any] = []
    try:
        if raw_text.startswith("[") or raw_text.startswith("{"):
            parsed = json.loads(raw_text)
            if isinstance(parsed, list):
                items = parsed
            elif isinstance(parsed, dict) and isinstance(parsed.get("frames"), list):
                items = parsed["frames"]
            elif isinstance(parsed, dict):
                items = [parsed]
        else:
            for ln in raw_text.splitlines():
                ln = ln.strip()
                if ln:
                    items.append(json.loads(ln))
    except ValueError as exc:
        _emit({"ok": False, "error": f"invalid JSON input: {exc}"}, as_json=bool(args.json))
        return 2

    for idx, item in enumerate(items):
        t_m = float(item.get("t_mono", item.get("t", idx * (1.0 / 30.0)))) if isinstance(item, dict) else idx * (1.0 / 30.0)
        ring.record(item, t_mono=t_m)

    sign_key = Path(args.sign_key).expanduser() if args.sign_key else None
    lib_dir = Path(args.clips).expanduser() if args.clips else None
    res = ring.capture_incident(
        kind=args.kind,
        expected_label=args.label or "",
        window_s=float(args.window),
        notes=args.notes or "",
        save=bool(args.clips and not args.output),
        library_dir=lib_dir,
        sign_key=sign_key,
    )
    if not res.get("ok"):
        _emit(res, as_json=bool(args.json))
        return 1

    if args.output:
        out_p = Path(args.output).expanduser()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            json.dumps(res["clip"], indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        res["path"] = str(out_p)
        if res.get("receipt"):
            rcpt_p = out_p.with_suffix(".receipt.json")
            rcpt_p.write_text(
                json.dumps(res["receipt"], indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            res["receipt_path"] = str(rcpt_p)

    if not args.include_frames:
        res = {k: v for k, v in res.items() if k != "clip"}
    _emit(res, as_json=bool(args.json))
    return 0


def _cmd_replay(args: argparse.Namespace) -> int:
    try:
        clips, receipt_checks, receipt_errors = _load_clips_and_verify_receipts(Path(args.clips))
        base_cfg = _load_json_arg(args.config, label="--config") if args.config else {}
        cand_cfg = _load_json_arg(args.candidate, label="--candidate") if args.candidate else {}
    except (OSError, ValueError) as exc:
        _emit({"ok": False, "error": str(exc)}, as_json=bool(args.json))
        return 2

    if not clips:
        _emit({"ok": False, "error": f"no incident clips found in {args.clips}"}, as_json=bool(args.json))
        return 2

    adp_name = args.adapter or None
    if args.autotune:
        out = auto_tune(
            clips,
            base_cfg,
            adapter=adp_name,
            use_ai=bool(args.use_ai),
        )
    elif args.diagnose:
        out = diagnose_clips(
            clips,
            base_cfg,
            adapter=adp_name,
            use_ai=bool(args.use_ai),
        )
    else:
        out = evaluate_patch(clips, base_cfg, cand_cfg, adapter=adp_name)
        out.pop("clips_before", None)
        out.pop("clips_after", None)

    out["receipt_checks"] = len(receipt_checks)
    out["receipt_errors"] = receipt_errors
    _emit(out, as_json=bool(args.json))
    return 0 if out.get("ok") and not receipt_errors else 1


def _cmd_ci_gate(args: argparse.Namespace) -> int:
    expect_key = str(args.expect_key or "").strip() or None
    require_signed = bool(args.require_signed)
    try:
        clips, receipt_checks, receipt_errors = _load_clips_and_verify_receipts(
            Path(args.clips),
            expect_key=expect_key,
            require_signed=require_signed,
        )
        base_cfg = _load_json_arg(args.config, label="--config")
        cand_cfg = _load_json_arg(args.candidate, label="--candidate")
    except (OSError, ValueError) as exc:
        out = {"ok": False, "passed": False, "exit_code": 2, "error": str(exc)}
        _emit(out, as_json=bool(args.json))
        return 2

    if not clips:
        out = {
            "ok": False,
            "passed": False,
            "exit_code": 2,
            "error": f"zero incident clips loaded from {args.clips} — refusing to pass on silence",
        }
        _emit(out, as_json=bool(args.json))
        return 2

    adp_name = args.adapter or None
    eval_res = evaluate_patch(
        clips,
        base_cfg,
        cand_cfg,
        adapter=adp_name,
        sanitize=bool(args.sanitize),
        allow_tradeoff=False,
    )
    eval_res.pop("clips_before", None)
    eval_res.pop("clips_after", None)

    passed = bool(eval_res.get("safe_to_apply", False)) and (len(receipt_errors) == 0)
    exit_code = 0 if passed else 1
    if receipt_errors and eval_res.get("safe_to_apply"):
        eval_res["verdict_reason"] = f"blocked: receipt verification failed ({receipt_errors[0]})"

    report: Dict[str, Any] = {
        **eval_res,
        "ok": True,
        "passed": passed,
        "exit_code": exit_code,
        "receipt_checks": len(receipt_checks),
        "receipt_errors": receipt_errors,
        "scorecard_receipt_path": "",
    }

    if args.receipt_out:
        sign_key = Path(args.sign_key).expanduser() if args.sign_key else None
        score_rcpt = create_receipt(
            report,
            subject_kind="eval_report",
            subject_id=f"ci_gate_{Path(args.clips).name}",
            adapter=str(args.adapter or clips[0].adapter or "generic"),
            key_path=sign_key,
        )
        out_path = write_receipt(score_rcpt, Path(args.receipt_out))
        report["scorecard_receipt_path"] = str(out_path)
        report["scorecard_signed"] = score_rcpt.signed

    if args.json:
        _emit(report, as_json=True)
    else:
        status_word = "PASS" if passed else "FAIL"
        print(
            f"[awblackbox ci-gate] {status_word} "
            f"({report['before']['passed']}/{report['total']} -> {report['after']['passed']}/{report['total']}) "
            f"— {report['verdict_reason']}"
        )
        if report["regressed_clips"]:
            print(f"  regressed_clips: {report['regressed_clips']}")
        if report["negative_regressions"]:
            print(f"  negative_regressions: {report['negative_regressions']}")
        if report["new_forbidden"]:
            print(f"  new_forbidden: {report['new_forbidden']}")
        if receipt_errors:
            print(f"  receipt_errors: {receipt_errors}")

    return exit_code


def _cmd_verify(args: argparse.Namespace) -> int:
    try:
        rcpt = load_receipt(Path(args.receipt))
    except ReceiptError as exc:
        _emit({"ok": False, "error": str(exc)}, as_json=bool(args.json))
        return 1
    expect_key = str(args.expect_key or "").strip() or None
    res = verify_receipt(
        rcpt,
        expect_key=expect_key,
        require_signed=bool(args.require_signed),
    )
    _emit(res, as_json=bool(args.json))
    return 0 if res["ok"] else 1


def _cmd_keygen(args: argparse.Namespace) -> int:
    try:
        out = generate_ed25519_keypair(
            Path(args.output) if args.output else None,
            overwrite=bool(args.overwrite),
        )
    except ReceiptError as exc:
        _emit({"ok": False, "error": str(exc)}, as_json=bool(args.json))
        return 1
    _emit(out, as_json=bool(args.json))
    return 0


def _run_self_test() -> int:
    """Zero-network end-to-end self-test verifying privacy, replay gate, canary rollback & receipts."""
    checks: List[Tuple[str, bool, str]] = []

    # 1. Privacy scrubbing & zero-pixel invariant
    ring = BlackBoxRing(maxlen=32)
    fr = ring.record(
        {
            "raw_frame": b"\x89PNG\r\nfake_pixels",
            "pcm_bytes": b"\x00\x01\x02",
            "password": "super-secret-password",
            "signals": {"action": "tap", "score": 0.85, "image_b64": "data:image/png;base64,AAAA"},
            "state": "active",
            "actions": ["tap"],
        },
        t_mono=100.0,
    )
    violations = find_media_violations(fr.to_dict())
    checks.append(("zero_media_scrub", not violations and "raw_frame" not in fr.signals, str(violations)))

    # 2. Shadow-replay pass & regression rejection
    pos_clip = IncidentClip(
        id="st_pos",
        label="tap",
        incident_kind="missed",
        negative=False,
        expected_actions=["tap"],
        forbidden_actions=["delete"],
        frames=[{"t": 0.0, "state": "active", "signals": {"action": "tap", "score": 0.60}}],
    )
    neg_clip = IncidentClip(
        id="st_neg",
        label="idle",
        incident_kind="false_positive",
        negative=True,
        expected_actions=[],
        forbidden_actions=["tap"],
        frames=[{"t": 0.0, "state": "idle", "signals": {"action": "tap", "score": 0.40}}],
    )
    good = evaluate_patch([pos_clip, neg_clip], {"trigger_threshold": 0.70}, {"trigger_threshold": 0.50})
    bad = evaluate_patch([pos_clip, neg_clip], {"trigger_threshold": 0.50}, {"trigger_threshold": 0.30})
    checks.append(
        (
            "shadow_replay_gate",
            bool(good["safe_to_apply"]) and (not bad["safe_to_apply"]) and bool(bad["new_forbidden"]),
            f"good={good['safe_to_apply']} bad={bad['safe_to_apply']}",
        )
    )

    # 3. Safety sanitizer strips immutable safety keys
    san = sanitize_patch({"safety_guard": False, "trigger_threshold": 9.9}, ring.adapter.patch_bounds())
    checks.append(
        (
            "safety_sanitizer",
            ("safety_guard" not in san) and san.get("trigger_threshold") == 0.99,
            str(san),
        )
    )

    # 4. Canary snapshot + auto-rollback + receipt verification
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        store = ConfigStore(d / "config.json")
        store.save({"trigger_threshold": 0.55})
        watcher = CanaryWatcher(store, ttl_s=180.0, min_frames=10)
        res = apply_patch_with_canary(
            store,
            {"trigger_threshold": 0.45},
            watcher=watcher,
            baseline_kpis={"jitter_rms": 0.002, "unknown_rate": 0.05},
            now_m=1000.0,
        )
        rb = watcher.check(
            kpis={"flight_ring_frames": 40, "jitter_rms": 0.050, "unknown_rate": 0.05},
            now_m=1030.0,
        )
        checks.append(
            (
                "canary_180s_rollback",
                bool(res["applied"]) and bool(rb["rolled_back"]) and store.load().get("trigger_threshold") == 0.55,
                f"rolled_back={rb.get('rolled_back')} cfg={store.load()}",
            )
        )

        # Receipt verify (signed when cryptography/awseal present, else honest unsigned)
        key_p: Optional[Path] = None
        if signing_backend_info()["ed25519_available"]:
            key_p = d / "test.key"
            generate_ed25519_keypair(key_p)
        rcpt = create_receipt(pos_clip.to_dict(), key_path=key_p)
        v_ok = verify_receipt(rcpt)
        tampered = rcpt.to_dict()
        tampered["payload"]["label"] = "tampered"
        v_bad = verify_receipt(tampered)
        checks.append(
            (
                "receipt_sign_verify",
                bool(v_ok["ok"]) and (not v_bad["ok"]) and (not v_bad["content_ok"]),
                f"signed={rcpt.signed} ok={v_ok['ok']} tampered_ok={v_bad['ok']}",
            )
        )

    failed = [c for c in checks if not c[1]]
    for name, ok, detail in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    return 0 if not failed else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="awblackbox",
        description="Zero-Video Perception Flight Recorder & Shadow-Replay Self-Tuner",
    )
    p.add_argument("--version", action="version", version=f"awblackbox {__version__}")
    p.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in zero-network self-test suite and exit 0 on pass",
    )

    sub = p.add_subparsers(dest="command")

    # status
    sp = sub.add_parser("status", help="Inspect adapters, library, config & signing backends")
    sp.add_argument("--clips", default="", help="Incident clips directory")
    sp.add_argument("--config", default="", help="Config JSON path")
    sp.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    sp.set_defaults(func=_cmd_status)

    # capture
    sp = sub.add_parser("capture", help="Freeze telemetry frames into a zero-media IncidentClip")
    sp.add_argument("--input", default="-", help="JSON/JSONL frames file or '-' for stdin")
    sp.add_argument("--kind", default="false_positive", help="Incident kind")
    sp.add_argument("--label", default="", help="Expected label")
    sp.add_argument("--adapter", default="generic", help="Adapter name")
    sp.add_argument("--window", type=float, default=10.0, help="Window seconds")
    sp.add_argument("--notes", default="", help="Optional incident notes")
    sp.add_argument("--output", default="", help="Write clip JSON directly to this path")
    sp.add_argument("--clips", default="", help="Save clip into this IncidentLibrary directory")
    sp.add_argument("--sign-key", default="", help="Optional Ed25519 private key path for receipt")
    sp.add_argument("--include-frames", action="store_true", help="Include full clip frames in output")
    sp.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    sp.set_defaults(func=_cmd_capture)

    # replay
    sp = sub.add_parser("replay", help="Shadow-replay clips against base/candidate config")
    sp.add_argument("--clips", required=True, help="Directory or file of IncidentClips")
    sp.add_argument("--config", default="", help="Baseline config JSON path or inline JSON")
    sp.add_argument("--candidate", default="", help="Candidate overrides JSON path or inline JSON")
    sp.add_argument("--adapter", default="", help="Adapter override name")
    sp.add_argument("--diagnose", action="store_true", help="Run root-cause diagnosis")
    sp.add_argument("--autotune", action="store_true", help="Run zero-regression auto-tuner")
    sp.add_argument("--use-ai", action="store_true", help="Enable sovereign AI patch proposer")
    sp.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    sp.set_defaults(func=_cmd_replay)

    # ci-gate
    sp = sub.add_parser(
        "ci-gate",
        help="Fail-closed Shadow-Replay CI Gate (exits 0 on pass, non-zero on ANY regression)",
    )
    sp.add_argument("--clips", required=True, help="Directory or file of incident clips / receipts")
    sp.add_argument("--config", required=True, help="Baseline config JSON file or inline JSON")
    sp.add_argument("--candidate", required=True, help="Candidate overrides JSON file or inline JSON")
    sp.add_argument("--adapter", default="", help="Optional adapter name override")
    sp.add_argument("--expect-key", default="", help="Expected trusted Ed25519 public key hex")
    sp.add_argument("--require-signed", action="store_true", help="Require valid Ed25519 receipts on all clips")
    sp.add_argument("--sanitize", action="store_true", help="Sanitize candidate patch before replay")
    sp.add_argument("--receipt-out", default="", help="Optional path to write scorecard FlightReceipt")
    sp.add_argument("--sign-key", default="", help="Optional Ed25519 key path to sign scorecard receipt")
    sp.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    sp.set_defaults(func=_cmd_ci_gate)

    # verify
    sp = sub.add_parser("verify", help="Verify a FlightReceipt JSON file")
    sp.add_argument("receipt", help="Path to FlightReceipt JSON")
    sp.add_argument("--expect-key", default="", help="Trusted publisher Ed25519 public key hex")
    sp.add_argument("--require-signed", action="store_true", help="Fail unless Ed25519 signed")
    sp.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    sp.set_defaults(func=_cmd_verify)

    # keygen
    sp = sub.add_parser("keygen", help="Generate an Ed25519 private key for signing flight receipts")
    sp.add_argument("--output", default="", help="Target private key file path")
    sp.add_argument("--overwrite", action="store_true", help="Overwrite existing key file")
    sp.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    sp.set_defaults(func=_cmd_keygen)

    # mcp
    sp = sub.add_parser("mcp", help="Start zero-dependency stdio JSON-RPC 2.0 MCP server")
    sp.add_argument("--clips", default="", help="Incident clips directory")
    sp.add_argument("--config", default="", help="Config JSON path")
    sp.add_argument("--adapter", default="", help="Default adapter name")
    sp.set_defaults(
        func=lambda a: mcp_main(
            clips_dir=Path(a.clips) if a.clips else None,
            config_path=Path(a.config) if a.config else None,
            adapter=a.adapter or None,
        )
    )

    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.self_test:
        return _run_self_test()
    fn = getattr(args, "func", None)
    if fn is None:
        parser.print_help()
        return 0
    return int(fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
