# awblackbox

**Zero-Video Perception Flight Recorder & Shadow-Replay Self-Tuner** (Apache-2.0).

Record bounded, privacy-scrubbed perception and control telemetry in RAM (never raw video pixels, PCM audio, screenshots, or secret text), freeze real-world misfires into deterministic incident clips, gate candidate parameter patches through a hard zero-regression shadow-replay engine, protect live deployments with a 180-second auto-rollback canary, and seal every clip and replay scorecard with canonical SHA-256 + Ed25519 flight receipts.

## Install

```bash
pip install awblackbox              # pure Python stdlib core (zero dependencies)
pip install "awblackbox[crypto]"    # enables Ed25519 signed receipts via cryptography
```

## 3-Line Quickstart

```python
import awblackbox as blackbox

@blackbox.watch
def on_perception_frame(frame):
    return {"state": "point", "actions": ["pointer.move"], "pointer": (0.52, 0.48)}
```

Any raw image bytes, PCM audio chunks, data-URIs, or secret text fields accidentally passed into `frame` are structurally hard-stripped before entering the bounded RAM ring (`BlackBoxRing(maxlen=900)`, `PointerRing(maxlen=240)`, `UndoRing(maxlen=64)`).

## Architecture

| Module | Purpose |
|---|---|
| `awblackbox.ring` | Bounded RAM rings (`BlackBoxRing`, `PointerRing`, `UndoRing`), `BlackBoxAdapter` protocol, zero-media privacy scrubber, `@blackbox.watch`, and passive KPI/anomaly engine (`high_jitter`, `stuck_standby`, `high_unknown_rate`, `high_undo_after_action`, plus custom rules). |
| `awblackbox.replay` | Deterministic shadow-replay evaluator (`evaluate_patch`, hard zero-regression `safe_to_apply` gate), safety sanitizer (`sanitize_patch`), sovereign AI patch proposer (OpenAI-compatible router + local agent fallback), and `code_level_escalation` pytest reproducer generator. |
| `awblackbox.canary` | Atomic JSON config snapshots (`tune-history.jsonl`), 180-second live canary regression watcher (`CanaryWatcher`), and one-call rollback (`rollback_config`). |
| `awblackbox.receipts` | Canonical SHA-256 + Ed25519 signed flight receipts (`create_receipt`, `verify_receipt`) with explicit `signed: bool` honesty — never fakes a signature. |
| `awblackbox.mcp_server` | Zero-dependency stdlib stdio JSON-RPC 2.0 MCP server (`awblackbox mcp`) exposing 7 flight-recorder and self-tuning tools. |
| `awblackbox.cli` | `awblackbox` CLI with `status`, `capture`, `replay`, `ci-gate`, `verify`, `keygen`, `mcp`, and `--self-test`. |
| `awblackbox.adapters` | Pluggable zero-PII adapters for spatial XR (`awxr`), voice (`voice`), robotics/MCAP (`robotics_mcap`), and computer-use UI agents (`ui_agent`). |

## Shadow-Replay CI Gate

Fail closed in CI whenever a parameter change regresses any signed incident clip or introduces a forbidden action:

```bash
awblackbox ci-gate \
  --clips ./incident_clips \
  --config ./config.base.json \
  --candidate ./config.candidate.json \
  --require-signed \
  --json
```

Exit codes:
- `0`: Pass — zero regressions, zero new forbidden actions, all receipts verified.
- `1`: Fail — regression, new forbidden action, or receipt tampering detected.
- `2`: Unjudged — missing or empty clips directory or malformed JSON (never passes on silence).

## Stdio MCP Server

Add `awblackbox` to any MCP-compatible agent client:

```json
{
  "mcpServers": {
    "awblackbox": {
      "command": "awblackbox",
      "args": ["mcp"]
    }
  }
}
```

Tools exposed: `blackbox_diagnostics`, `blackbox_incident_capture`, `blackbox_eval_patch`, `blackbox_diagnose`, `blackbox_apply`, `blackbox_rollback`, `blackbox_verify_receipt`.

## License

Apache License 2.0 — see [LICENSE](LICENSE).
