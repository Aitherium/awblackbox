# Changelog

All notable changes to `awblackbox` will be documented in this file.

## [0.1.0] - 2026-12-29

### Added

- Initial public release of `awblackbox`: zero-video perception flight recorder (`BlackBoxRing`, `PointerRing`, `UndoRing`, `@blackbox.watch`) with structural media/PII scrubbing.
- Deterministic shadow-replay self-tuner (`evaluate_patch`, hard zero-regression `ci-gate`), 180-second live canary rollback (`CanaryWatcher`), canonical SHA-256 + Ed25519 flight receipts, pluggable XR/voice/robotics/UI adapters, CLI, and stdio MCP server (`awblackbox mcp`).
