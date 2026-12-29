"""awblackbox.adapters — Registry of zero-PII perception & control adapters.

Provides four production adapters conforming to `awblackbox.ring.BlackBoxAdapter`:
- ``awxr``: 21-point hand landmarks, 47-bone 360° pose, face box/depth, cursor, and undo signals.
- ``voice``: Zero-audio `awvoice` / Aither Hello telemetry (VAD, RMS, MFCC stats, wakeword, barge-in).
- ``robotics_mcap``: DarkMatter (`dm-anim/1`) + ROS2/MCAP-compatible embodied-AI & robotics telemetry.
- ``ui_agent``: Zero-screenshot `awdesk` / `AitherBrowser` DOM/a11y structural deltas & user revert signals.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Sequence

from ..ring import BlackBoxAdapter, GenericAdapter
from .awxr_adapter import AwxrAdapter
from .robotics_mcap_adapter import RoboticsMcapAdapter
from .ui_agent_adapter import UiAgentAdapter
from .voice_adapter import VoiceAdapter

AdapterFactory = Callable[..., BlackBoxAdapter]

_CANONICAL_ADAPTERS: Dict[str, AdapterFactory] = {
    "awxr": AwxrAdapter,
    "robotics_mcap": RoboticsMcapAdapter,
    "ui_agent": UiAgentAdapter,
    "voice": VoiceAdapter,
}

_ALIASES: Dict[str, str] = {
    # awxr
    "awxr": "awxr",
    "xr": "awxr",
    "hand_cam": "awxr",
    "handcam": "awxr",
    "gesture": "awxr",
    "gestures": "awxr",
    # voice
    "voice": "voice",
    "awvoice": "voice",
    "aither_hello": "voice",
    "aither-hello": "voice",
    "hello": "voice",
    "vad": "voice",
    # robotics / DarkMatter / MCAP
    "robotics_mcap": "robotics_mcap",
    "robotics-mcap": "robotics_mcap",
    "robotics": "robotics_mcap",
    "mcap": "robotics_mcap",
    "ros2": "robotics_mcap",
    "dm_anim": "robotics_mcap",
    "dm-anim": "robotics_mcap",
    "darkmatter": "robotics_mcap",
    # UI / computer-use agent
    "ui_agent": "ui_agent",
    "ui-agent": "ui_agent",
    "ui": "ui_agent",
    "awdesk": "ui_agent",
    "aitherbrowser": "ui_agent",
    "browser": "ui_agent",
    "computer_use": "ui_agent",
    "computer-use": "ui_agent",
}

ADAPTER_REGISTRY: Dict[str, AdapterFactory] = dict(_CANONICAL_ADAPTERS)


def register_adapter(
    name: str,
    factory: AdapterFactory,
    *,
    aliases: Sequence[str] = (),
    overwrite: bool = False,
) -> None:
    """Register a custom `BlackBoxAdapter` factory under `name` (and optional aliases)."""
    key = str(name or "").strip().lower()
    if not key:
        raise ValueError("adapter name must be non-empty")
    if key in _CANONICAL_ADAPTERS and not overwrite:
        raise ValueError(f"adapter {key!r} is already registered (pass overwrite=True to replace)")
    _CANONICAL_ADAPTERS[key] = factory
    ADAPTER_REGISTRY[key] = factory
    _ALIASES[key] = key
    for alias in aliases:
        a = str(alias or "").strip().lower()
        if a:
            _ALIASES[a] = key


def list_adapters(*, include_generic: bool = False) -> List[str]:
    """Return sorted canonical names of all registered zero-PII adapters."""
    names = sorted(_CANONICAL_ADAPTERS.keys())
    if include_generic and "generic" not in names:
        names.append("generic")
        names.sort()
    return names


def get_adapter(name: str, **kwargs: Any) -> BlackBoxAdapter:
    """Instantiate a registered adapter by canonical name or alias.

    Supports ``"generic"`` as well as all registered adapters and their aliases.
    Raises ``KeyError`` for unknown adapter names.
    """
    raw = str(name or "").strip().lower()
    if raw == "generic":
        return GenericAdapter(**kwargs)
    canonical = _ALIASES.get(raw)
    if canonical is None:
        available = ", ".join(list_adapters(include_generic=True))
        raise KeyError(f"Unknown awblackbox adapter {name!r}; available: {available}")
    factory = _CANONICAL_ADAPTERS[canonical]
    return factory(**kwargs)


__all__ = [
    "ADAPTER_REGISTRY",
    "AwxrAdapter",
    "RoboticsMcapAdapter",
    "UiAgentAdapter",
    "VoiceAdapter",
    "get_adapter",
    "list_adapters",
    "register_adapter",
]
