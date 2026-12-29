"""awblackbox — Zero-Video Perception Flight Recorder & Shadow-Replay Self-Tuner.

Record bounded, privacy-scrubbed perception telemetry in RAM (never raw pixels,
PCM audio, or secret text), deterministically shadow-replay candidate threshold
patches against frozen incident clips with a hard zero-regression gate, guard
live deployments with a 180-second auto-rollback canary, and seal every clip
and replay scorecard with canonical SHA-256 + Ed25519 flight receipts.
"""

from __future__ import annotations

__version__ = "0.1.0"

from .canary import (
    DEFAULT_CANARY_TTL_S,
    CanaryWatcher,
    ConfigStore,
    apply_patch_with_canary,
    rollback_config,
)
from .mcp_server import BlackBoxMcp
from .receipts import (
    RECEIPT_SCHEMA_VERSION,
    FlightReceipt,
    ReceiptError,
    canonical_json_bytes,
    create_receipt,
    generate_ed25519_keypair,
    load_receipt,
    seal_directory_with_awseal,
    sha256_canonical,
    sign_receipt,
    signing_backend_info,
    verify_receipt,
    write_receipt,
)
from .replay import (
    GLOBAL_IMMUTABLE_SAFETY_KEYS,
    IncidentLibrary,
    auto_tune,
    code_level_escalation,
    diagnose_clips,
    evaluate_clip,
    evaluate_patch,
    propose_ai_patches,
    resolve_adapter,
    sanitize_patch,
    sanitize_patch_detailed,
)
from .ring import (
    CLIP_SCHEMA_VERSION,
    FORBIDDEN_MEDIA_KEYS,
    AnomalyRule,
    BlackBox,
    BlackBoxAdapter,
    BlackBoxRing,
    ClipEvalResult,
    FrameRecord,
    GenericAdapter,
    IncidentClip,
    PatchBounds,
    PointerRing,
    UndoRing,
    compute_pointer_jitter,
    find_media_violations,
    get_default_blackbox,
    is_forbidden_media_key,
    scrub_media_payload,
    watch,
)

__all__ = [
    "__version__",
    "CLIP_SCHEMA_VERSION",
    "DEFAULT_CANARY_TTL_S",
    "FORBIDDEN_MEDIA_KEYS",
    "GLOBAL_IMMUTABLE_SAFETY_KEYS",
    "RECEIPT_SCHEMA_VERSION",
    "AnomalyRule",
    "BlackBox",
    "BlackBoxAdapter",
    "BlackBoxMcp",
    "BlackBoxRing",
    "CanaryWatcher",
    "ClipEvalResult",
    "ConfigStore",
    "FlightReceipt",
    "FrameRecord",
    "GenericAdapter",
    "IncidentClip",
    "IncidentLibrary",
    "PatchBounds",
    "PointerRing",
    "ReceiptError",
    "UndoRing",
    "apply_patch_with_canary",
    "auto_tune",
    "canonical_json_bytes",
    "code_level_escalation",
    "compute_pointer_jitter",
    "create_receipt",
    "diagnose_clips",
    "evaluate_clip",
    "evaluate_patch",
    "find_media_violations",
    "generate_ed25519_keypair",
    "get_default_blackbox",
    "is_forbidden_media_key",
    "load_receipt",
    "propose_ai_patches",
    "resolve_adapter",
    "rollback_config",
    "sanitize_patch",
    "sanitize_patch_detailed",
    "scrub_media_payload",
    "seal_directory_with_awseal",
    "sha256_canonical",
    "sign_receipt",
    "signing_backend_info",
    "verify_receipt",
    "watch",
    "write_receipt",
]
