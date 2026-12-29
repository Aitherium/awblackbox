"""awblackbox.adapters.voice_adapter — Zero-Audio `awvoice` / Aither Hello Adapter.

Records ONLY structured acoustic/control telemetry:
- VAD probability (`vad_prob`)
- RMS energy (`rms_energy`, optional `rms_dbfs`)
- MFCC summary statistics (`mfcc_summary`: compact mean/std/min/max/delta_energy)
- Wakeword score (`wakeword_score`, `wakeword_id`)
- Barge-in trigger (`barge_in_trigger`)
- Cancel / undo flags (`cancel_flag`, `undo_flag`)
- Echo-cancellation & TTS playback state (`tts_active`, `echo_cancel_active`)

Hard-strips ANY raw PCM/WAV/MP3/Opus audio bytes, sample waveforms, base64 audio,
voiceprints, or raw speech transcripts before constructing `FrameRecord`.
"""

from __future__ import annotations

import math
import struct
import time
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple

from ..ring import (
    BlackBoxRing,
    ClipEvalResult,
    FrameRecord,
    IncidentClip,
    PatchBounds,
    is_forbidden_media_key,
)

VOICE_FORBIDDEN_AUDIO_KEYS: FrozenSet[str] = frozenset(
    {
        "pcm",
        "pcm16",
        "pcm_bytes",
        "raw_pcm",
        "wav",
        "wav_bytes",
        "audio",
        "raw_audio",
        "audio_bytes",
        "audio_chunk",
        "audio_buffer",
        "audio_data",
        "audio_b64",
        "audio_uri",
        "speech_buf",
        "chunk",
        "mic_buffer",
        "tts_audio",
        "tts_bytes",
        "samples",
        "raw_samples",
        "waveform",
        "spectrogram",
        "mp3",
        "opus",
        "flac",
        "ogg",
        "aac",
        "webm",
        "transcript",
        "raw_transcript",
        "utterance_text",
        "spoken_text",
        "voiceprint",
        "speaker_embedding",
    }
)

VOICE_SAFE_TUNE_BOUNDS: Dict[str, Tuple[float, float]] = {
    "vad_threshold": (0.15, 0.95),
    "vad_release_threshold": (0.10, 0.85),
    "rms_min_energy": (0.005, 0.50),
    "wakeword_threshold": (0.30, 0.98),
    "barge_in_rms_threshold": (0.05, 0.85),
    "barge_in_vad_threshold": (0.35, 0.98),
    "barge_in_min_frames": (1.0, 12.0),
    "speech_start_frames": (1.0, 10.0),
    "end_of_utterance_s": (0.20, 2.50),
    "refractory_s": (0.05, 2.00),
    "tts_echo_margin": (0.0, 0.40),
}

VOICE_IMMUTABLE_SAFETY_KEYS: FrozenSet[str] = frozenset(
    {
        "privacy_zero_audio",
        "zero_audio",
        "allow_raw_media",
        "persist_audio",
        "barge_in_safety_lock",
        "cancel_always_enabled",
        "safety_guard",
    }
)

VOICE_DEFAULT_CONFIG: Dict[str, Any] = {
    "privacy_zero_audio": True,
    "barge_in_safety_lock": True,
    "cancel_always_enabled": True,
    "vad_threshold": 0.55,
    "vad_release_threshold": 0.35,
    "rms_min_energy": 0.04,
    "wakeword_threshold": 0.72,
    "barge_in_rms_threshold": 0.22,
    "barge_in_vad_threshold": 0.75,
    "barge_in_min_frames": 3,
    "speech_start_frames": 2,
    "end_of_utterance_s": 0.65,
    "refractory_s": 0.25,
    "tts_echo_margin": 0.15,
}

_MAX_MFCC_COEFFS = 13


def _enforce_vad_hysteresis(patch: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure `vad_release_threshold` stays at least 0.05 below `vad_threshold`."""
    out = dict(patch)
    if "vad_threshold" in out and "vad_release_threshold" in out:
        hi_thr = float(out["vad_threshold"])
        lo_thr = float(out["vad_release_threshold"])
        if lo_thr > hi_thr - 0.05:
            b_lo, b_hi = VOICE_SAFE_TUNE_BOUNDS["vad_release_threshold"]
            out["vad_release_threshold"] = round(max(b_lo, min(b_hi, hi_thr - 0.08)), 5)
    return out


def _safe_float(val: Any, default: Optional[float] = None) -> Optional[float]:
    if isinstance(val, bool) or val is None:
        return default
    try:
        fv = float(val)
        return fv if math.isfinite(fv) else default
    except (TypeError, ValueError):
        return default


def _is_forbidden_audio_key(key: str) -> bool:
    low = str(key or "").strip().lower()
    return low in VOICE_FORBIDDEN_AUDIO_KEYS or is_forbidden_media_key(low)


def _is_raw_audio_value(val: Any) -> bool:
    if isinstance(val, (bytes, bytearray, memoryview)):
        return True
    if isinstance(val, str):
        low = val[:40].strip().lower()
        if low.startswith(("data:audio/", "riff", "fLaC".lower(), "ogg")):
            return True
    if isinstance(val, (list, tuple)) and len(val) > 64:
        return True
    if hasattr(val, "tobytes") and hasattr(val, "ndim"):
        return True
    return False


def pcm16_scalar_rms(chunk: bytes) -> float:
    """Compute normalized `[0.0, 1.0]` scalar RMS from transient 16-bit PCM bytes without retaining them."""
    if not chunk:
        return 0.0
    n = len(chunk) // 2
    if n <= 0:
        return 0.0
    samples = struct.unpack(f"<{n}h", chunk[: n * 2])
    mean_sq = sum(s * s for s in samples) / float(n)
    return round(min(1.0, math.sqrt(mean_sq) / 32768.0), 5)


def _sanitize_mfcc_summary(raw: Any) -> Dict[str, Any]:
    """Allow ONLY compact numeric MFCC summary statistics (up to 13 coefficients)."""
    if isinstance(raw, (list, tuple)):
        vals = [
            round(float(v), 4)
            for v in (_safe_float(x) for x in raw[:_MAX_MFCC_COEFFS])
            if v is not None
        ]
        if not vals:
            return {}
        mean_v = round(sum(vals) / len(vals), 4)
        var_v = sum((x - mean_v) ** 2 for x in vals) / len(vals)
        return {
            "mean": vals,
            "min": round(min(vals), 4),
            "max": round(max(vals), 4),
            "energy_std": round(math.sqrt(var_v), 4),
        }
    if not isinstance(raw, dict):
        return {}
    out: Dict[str, Any] = {}
    for vec_key in ("mean", "std", "delta_mean"):
        seq = raw.get(vec_key)
        if isinstance(seq, (list, tuple)) and len(seq) <= 32:
            cleaned = [
                round(float(v), 4)
                for v in (_safe_float(x) for x in seq[:_MAX_MFCC_COEFFS])
                if v is not None
            ]
            if cleaned:
                out[vec_key] = cleaned
    for scalar_key in ("min", "max", "energy_mean", "energy_std", "delta_energy", "spectral_centroid_hz"):
        fv = _safe_float(raw.get(scalar_key))
        if fv is not None:
            out[scalar_key] = round(fv, 4)
    return out


class VoiceAdapter:
    """Zero-audio `awvoice` / Aither Hello BlackBoxAdapter."""

    name: str = "voice"

    def __init__(
        self,
        *,
        replay_hook: Optional[Callable[[IncidentClip, Dict[str, Any]], ClipEvalResult]] = None,
        defaults: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._replay_hook = replay_hook
        self._defaults: Dict[str, Any] = dict(VOICE_DEFAULT_CONFIG)
        if isinstance(defaults, dict):
            self._defaults.update(defaults)
        self._bounds = PatchBounds(
            numeric_bounds=dict(VOICE_SAFE_TUNE_BOUNDS),
            immutable_keys=VOICE_IMMUTABLE_SAFETY_KEYS,
            invariants=(_enforce_vad_hysteresis,),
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
        """Capture one zero-audio voice frame; hard-strips all PCM/WAV/transcript fields."""
        t_m = float(t_mono) if t_mono is not None else time.monotonic()
        wall = float(ts) if ts is not None else round(time.time(), 3)

        in_d = raw_input if isinstance(raw_input, dict) else {}
        out_d = output if isinstance(output, dict) else {}

        # Audit and hard-strip any accidentally passed audio buffers or transcripts.
        # Never store the stripped key names or values in the FrameRecord.
        stripped_count = 0
        for src in (in_d, out_d):
            for k, v in src.items():
                if _is_forbidden_audio_key(str(k)) or _is_raw_audio_value(v):
                    stripped_count += 1

        def _pick(key: str, default: Any = None) -> Any:
            if key in out_d and not _is_raw_audio_value(out_d[key]):
                return out_d[key]
            if key in in_d and not _is_raw_audio_value(in_d[key]):
                return in_d[key]
            return default

        vad_prob = _safe_float(_pick("vad_prob", _pick("vad")), 0.0) or 0.0
        vad_prob = round(max(0.0, min(1.0, vad_prob)), 4)

        rms_raw = _safe_float(_pick("rms_energy", _pick("rms")), 0.0) or 0.0
        # Support int16 RMS (e.g. awxr.voice.pcm16_rms in 0..32768) by normalizing if > 1.0
        rms_energy = rms_raw / 32768.0 if rms_raw > 1.0 else rms_raw
        rms_energy = round(max(0.0, min(1.0, rms_energy)), 5)

        wakeword_score = _safe_float(_pick("wakeword_score", _pick("wake_score")), 0.0) or 0.0
        wakeword_score = round(max(0.0, min(1.0, wakeword_score)), 4)

        barge_in_trigger = bool(_pick("barge_in_trigger", _pick("barge_in", False)))
        cancel_flag = bool(_pick("cancel_flag", _pick("cancel", False)))
        undo_flag = bool(_pick("undo_flag", _pick("undo", False)))
        tts_active = bool(_pick("tts_active", _pick("speaking", False)))
        echo_cancel_active = bool(_pick("echo_cancel_active", _pick("echo_cancel", True)))

        mfcc_summary = _sanitize_mfcc_summary(_pick("mfcc_summary", _pick("mfcc")))

        signals: Dict[str, Any] = {
            "vad_prob": vad_prob,
            "rms_energy": rms_energy,
            "wakeword_score": wakeword_score,
            "barge_in_trigger": barge_in_trigger,
            "cancel_flag": cancel_flag,
            "undo_flag": undo_flag,
            "tts_active": tts_active,
            "echo_cancel_active": echo_cancel_active,
        }
        if mfcc_summary:
            signals["mfcc_summary"] = mfcc_summary

        wake_id = _pick("wakeword_id")
        if isinstance(wake_id, str) and wake_id.strip():
            # Allow only short alphanumeric/underscore wakeword identifiers (never transcripts)
            clean_wid = "".join(ch for ch in wake_id.strip() if ch.isalnum() or ch in ("_", "-"))[:32]
            if clean_wid:
                signals["wakeword_id"] = clean_wid

        noise_floor = _safe_float(_pick("noise_floor_rms"))
        if noise_floor is not None:
            signals["noise_floor_rms"] = round(max(0.0, noise_floor), 5)
        snr_db = _safe_float(_pick("snr_db"))
        if snr_db is not None:
            signals["snr_db"] = round(snr_db, 2)

        actions: List[str] = []
        raw_actions = _pick("actions")
        if isinstance(raw_actions, (list, tuple)):
            for a in raw_actions:
                sa = str(a or "").strip()
                if sa and sa not in actions:
                    actions.append(sa)
        if cancel_flag and "voice.cancel" not in actions:
            actions.append("voice.cancel")
        if undo_flag and "voice.undo" not in actions:
            actions.append("voice.undo")
        if barge_in_trigger and "voice.barge_in" not in actions:
            actions.append("voice.barge_in")

        state = str(
            _pick("phase")
            or _pick("state")
            or (
                "cancelled"
                if (cancel_flag or undo_flag)
                else ("barge_in" if barge_in_trigger else ("tts_gated" if tts_active else ("hearing" if vad_prob >= 0.5 else "listening")))
            )
        )

        metrics: Dict[str, float] = {
            "vad_prob": vad_prob,
            "rms_energy": rms_energy,
            "wakeword_score": wakeword_score,
        }
        if snr_db is not None:
            metrics["snr_db"] = round(snr_db, 2)
        if mfcc_summary.get("energy_mean") is not None:
            metrics["mfcc_energy_mean"] = float(mfcc_summary["energy_mean"])
        elif isinstance(mfcc_summary.get("mean"), list) and mfcc_summary["mean"]:
            metrics["mfcc_c0"] = float(mfcc_summary["mean"][0])

        flags: Dict[str, bool] = {
            "has_subject": bool(vad_prob > 0.05 or rms_energy > 0.005 or wakeword_score > 0.05 or cancel_flag or undo_flag),
            "barge_in": barge_in_trigger,
            "cancel_flag": cancel_flag,
            "undo_flag": undo_flag,
            "tts_active": tts_active,
            "echo_cancel_active": echo_cancel_active,
            "safety_paused": bool(tts_active and not barge_in_trigger),
        }

        meta: Dict[str, Any] = {
            "adapter": self.name,
            "zero_audio_enforced": True,
            "audio_stripped": stripped_count > 0,
            "stripped_count": stripped_count,
        }

        return FrameRecord(
            t_mono=t_m,
            ts=wall,
            state=state,
            signals=signals,
            actions=actions,
            events=[],
            pointer=None,
            metrics=metrics,
            flags=flags,
            meta=meta,
        )

    def record_cancel_or_undo(
        self,
        ring: BlackBoxRing,
        signal: str = "voice_cancel",
        *,
        window_s: float = 3.0,
        t_mono: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Correlate a spoken cancel/undo command with the most recent voice/agent action."""
        return ring.record_undo(signal=str(signal or "voice_cancel")[:24], window_s=window_s, t_mono=t_mono)

    def replay_clip(
        self,
        clip: IncidentClip,
        config: Dict[str, Any],
    ) -> ClipEvalResult:
        """Deterministically replay a zero-audio voice IncidentClip under candidate `config`."""
        if self._replay_hook is not None:
            return self._replay_hook(clip, dict(config or {}))

        cfg = self.default_config()
        if isinstance(config, dict):
            cfg.update(config)

        vad_thr = float(cfg.get("vad_threshold", 0.55))
        vad_rel = min(vad_thr - 0.04, float(cfg.get("vad_release_threshold", 0.35)))
        rms_min = float(cfg.get("rms_min_energy", 0.04))
        wake_thr = float(cfg.get("wakeword_threshold", 0.72))
        barge_rms = float(cfg.get("barge_in_rms_threshold", 0.22))
        barge_vad = float(cfg.get("barge_in_vad_threshold", 0.75))
        barge_min_f = max(1, int(round(float(cfg.get("barge_in_min_frames", 3)))))
        speech_start_f = max(1, int(round(float(cfg.get("speech_start_frames", 2)))))
        eou_s = max(0.05, float(cfg.get("end_of_utterance_s", 0.65)))
        refractory_s = max(0.0, float(cfg.get("refractory_s", 0.25)))
        tts_echo_margin = max(0.0, float(cfg.get("tts_echo_margin", 0.15)))
        cancel_always = bool(cfg.get("cancel_always_enabled", True))

        state_counts: Dict[str, int] = {}
        action_counts: Dict[str, int] = {}
        event_trace: List[Dict[str, Any]] = []
        last_action_at: Dict[str, float] = {}

        in_speech = False
        voiced_streak = 0
        barge_streak = 0
        silence_since: Optional[float] = None

        total_frames = 0
        signal_frames = 0
        tts_frames = 0
        max_vad = 0.0
        max_rms = 0.0
        max_wake = 0.0
        barge_count = 0
        cancel_count = 0

        for idx, fr in enumerate(clip.frames):
            if not isinstance(fr, dict):
                continue
            total_frames += 1
            rel_t = float(_safe_float(fr.get("t"), idx * 0.02) or 0.0)
            sig = fr.get("signals") if isinstance(fr.get("signals"), dict) else {}
            flags = fr.get("flags") if isinstance(fr.get("flags"), dict) else {}

            vad = float(_safe_float(sig.get("vad_prob"), 0.0) or 0.0)
            rms = float(_safe_float(sig.get("rms_energy"), 0.0) or 0.0)
            wake = float(_safe_float(sig.get("wakeword_score"), 0.0) or 0.0)
            barge_flag = bool(sig.get("barge_in_trigger", flags.get("barge_in", False)))
            cancel_flag = bool(sig.get("cancel_flag", flags.get("cancel_flag", False)))
            undo_flag = bool(sig.get("undo_flag", flags.get("undo_flag", False)))
            tts_active = bool(sig.get("tts_active", flags.get("tts_active", False)))
            ec_active = bool(sig.get("echo_cancel_active", flags.get("echo_cancel_active", True)))

            if vad > max_vad:
                max_vad = vad
            if rms > max_rms:
                max_rms = rms
            if wake > max_wake:
                max_wake = wake
            if vad > 0.05 or rms > 0.005 or wake > 0.05 or cancel_flag or undo_flag:
                signal_frames += 1
            if tts_active:
                tts_frames += 1

            emitted: List[str] = []
            state = "listening"

            # 1) Hard cancel / undo always wins
            if cancel_always and (cancel_flag or undo_flag):
                state = "cancelled"
                in_speech = False
                voiced_streak = 0
                barge_streak = 0
                silence_since = None
                if cancel_flag and (rel_t - last_action_at.get("voice.cancel", -1e9)) >= 0.05:
                    emitted.append("voice.cancel")
                    last_action_at["voice.cancel"] = rel_t
                    cancel_count += 1
                if undo_flag and (rel_t - last_action_at.get("voice.undo", -1e9)) >= 0.05:
                    emitted.append("voice.undo")
                    last_action_at["voice.undo"] = rel_t
                    cancel_count += 1
            # 2) TTS playback echo-rejection & barge-in gate
            elif tts_active:
                eff_barge_rms = barge_rms + (0.0 if ec_active else tts_echo_margin)
                barge_hit = (vad >= barge_vad and rms >= eff_barge_rms) or (
                    barge_flag and rms >= eff_barge_rms and vad >= min(barge_vad, 0.50)
                )
                if barge_hit:
                    barge_streak += 1
                    if barge_streak >= barge_min_f and (rel_t - last_action_at.get("voice.barge_in", -1e9)) >= refractory_s:
                        emitted.append("voice.barge_in")
                        last_action_at["voice.barge_in"] = rel_t
                        barge_count += 1
                        barge_streak = 0
                        state = "barge_in"
                    else:
                        state = "tts_gated"
                else:
                    barge_streak = 0
                    state = "tts_gated"
                in_speech = False
                voiced_streak = 0
                silence_since = None
            # 3) Normal listening: wakeword + VAD speech endpointing
            else:
                barge_streak = 0
                if wake >= wake_thr and vad >= vad_thr and rms >= rms_min:
                    if (rel_t - last_action_at.get("voice.wake", -1e9)) >= refractory_s:
                        emitted.append("voice.wake")
                        last_action_at["voice.wake"] = rel_t
                    state = "wake_detected"

                if not in_speech:
                    if vad >= vad_thr and rms >= rms_min:
                        voiced_streak += 1
                        if voiced_streak >= speech_start_f:
                            in_speech = True
                            silence_since = None
                            if (rel_t - last_action_at.get("voice.speech_start", -1e9)) >= refractory_s:
                                emitted.append("voice.speech_start")
                                last_action_at["voice.speech_start"] = rel_t
                            if state == "listening":
                                state = "hearing"
                    else:
                        voiced_streak = 0
                else:
                    if state == "listening":
                        state = "hearing"
                    if vad >= vad_rel and rms >= rms_min * 0.7:
                        silence_since = None
                    else:
                        if silence_since is None:
                            silence_since = rel_t
                        elif (rel_t - silence_since) >= eou_s:
                            in_speech = False
                            voiced_streak = 0
                            silence_since = None
                            emitted.append("voice.speech_end")
                            last_action_at["voice.speech_end"] = rel_t
                            state = "listening"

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
        signal_ratio = round(signal_frames / max(1, total_frames), 3)
        low_visibility = bool(exp_actions and signal_ratio < 0.25)
        passed = bool(actions_ok and states_ok and not forbidden_fired)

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
            event_trace=event_trace[:40],
            features={
                "max_vad_prob": round(max_vad, 4),
                "max_rms_energy": round(max_rms, 5),
                "max_wakeword_score": round(max_wake, 4),
                "barge_in_count": barge_count,
                "cancel_count": cancel_count,
                "tts_active_frames": tts_frames,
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
        """Compute rolling zero-audio voice KPIs and acoustic anomaly codes."""
        del pointer_points, window_s
        n = len(frames)
        if n == 0:
            return {
                "avg_vad_prob": 0.0,
                "avg_rms_energy": 0.0,
                "peak_rms_energy": 0.0,
                "wake_event_count": 0,
                "barge_in_count": 0,
                "cancel_count": 0,
                "tts_echo_leak_rate": 0.0,
                "echo_cancel_rate": 1.0,
                "undo_after_voice_count": 0,
                "anomalies": [],
            }

        vads = [float(f.signals.get("vad_prob", f.metrics.get("vad_prob", 0.0))) for f in frames]
        rmss = [float(f.signals.get("rms_energy", f.metrics.get("rms_energy", 0.0))) for f in frames]
        wakes = sum(1 for f in frames if "voice.wake" in f.actions)
        barges = sum(1 for f in frames if "voice.barge_in" in f.actions or f.flags.get("barge_in"))
        cancels = sum(1 for f in frames if f.flags.get("cancel_flag") or f.flags.get("undo_flag"))
        tts_frames = [f for f in frames if f.flags.get("tts_active")]
        tts_leaks = sum(1 for f in tts_frames if "voice.barge_in" in f.actions or "voice.wake" in f.actions)
        ec_on = sum(1 for f in frames if f.flags.get("echo_cancel_active", True))

        avg_vad = round(sum(vads) / n, 4)
        avg_rms = round(sum(rmss) / n, 5)
        peak_rms = round(max(rmss), 5)
        tts_leak_rate = round(tts_leaks / len(tts_frames), 3) if tts_frames else 0.0
        ec_rate = round(ec_on / n, 3)

        anomalies: List[str] = []
        if barges >= 4:
            anomalies.append("high_false_barge_in")
        if cancels >= 3:
            anomalies.append("high_voice_cancel_rate")
        if len(tts_frames) >= 5 and tts_leak_rate >= 0.30:
            anomalies.append("high_tts_echo_leak")
        if n >= 20 and peak_rms < 0.001:
            anomalies.append("dead_mic_silence")

        return {
            "avg_vad_prob": avg_vad,
            "avg_rms_energy": avg_rms,
            "peak_rms_energy": peak_rms,
            "wake_event_count": wakes,
            "barge_in_count": barges,
            "cancel_count": cancels,
            "tts_echo_leak_rate": tts_leak_rate,
            "echo_cancel_rate": ec_rate,
            "undo_after_voice_count": len(undo_events),
            "anomalies": anomalies,
        }

    def diagnose_finding(
        self,
        clip: IncidentClip,
        eval_result: ClipEvalResult,
        config: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """Diagnose voice false wakes, TTS echo barge-in leaks, or missed wakes."""
        findings: List[Dict[str, Any]] = []
        if not eval_result.passed and eval_result.forbidden_fired:
            if "voice.barge_in" in eval_result.forbidden_fired:
                cur_rms = float(config.get("barge_in_rms_threshold", 0.22))
                cur_vad = float(config.get("barge_in_vad_threshold", 0.75))
                cur_mf = int(config.get("barge_in_min_frames", 3))
                findings.append(
                    {
                        "category": "tts_echo_barge_in_leak",
                        "severity": "high",
                        "clip_id": clip.id,
                        "label": clip.label,
                        "summary": (
                            f"Voice clip '{clip.id}' triggered forbidden barge-in during TTS; "
                            "raise barge-in RMS/VAD thresholds and confirm frames."
                        ),
                        "evidence": {
                            "forbidden_fired": eval_result.forbidden_fired,
                            "max_rms_energy": eval_result.features.get("max_rms_energy"),
                        },
                        "candidate_bundles": [
                            {
                                "name": "tighten_barge_in_echo_gate",
                                "overrides": {
                                    "barge_in_rms_threshold": round(min(0.85, cur_rms + 0.14), 4),
                                    "barge_in_vad_threshold": round(min(0.98, cur_vad + 0.10), 4),
                                    "barge_in_min_frames": min(12, cur_mf + 2),
                                },
                            }
                        ],
                    }
                )
            elif "voice.wake" in eval_result.forbidden_fired:
                cur_w = float(config.get("wakeword_threshold", 0.72))
                cur_v = float(config.get("vad_threshold", 0.55))
                findings.append(
                    {
                        "category": "false_wakeword_trigger",
                        "severity": "high",
                        "clip_id": clip.id,
                        "label": clip.label,
                        "summary": (
                            f"Voice clip '{clip.id}' false-triggered wakeword "
                            f"(max_wakeword_score={eval_result.features.get('max_wakeword_score')})."
                        ),
                        "evidence": {"max_wakeword_score": eval_result.features.get("max_wakeword_score")},
                        "candidate_bundles": [
                            {
                                "name": "raise_wakeword_threshold",
                                "overrides": {
                                    "wakeword_threshold": round(min(0.98, cur_w + 0.12), 4),
                                    "vad_threshold": round(min(0.95, cur_v + 0.08), 4),
                                },
                            }
                        ],
                    }
                )
        elif not eval_result.passed and not eval_result.actions_ok and not eval_result.low_visibility:
            if "voice.wake" in eval_result.expected_actions:
                cur_w = float(config.get("wakeword_threshold", 0.72))
                cur_r = float(config.get("rms_min_energy", 0.04))
                findings.append(
                    {
                        "category": "missed_wakeword",
                        "severity": "medium",
                        "clip_id": clip.id,
                        "label": clip.label,
                        "summary": (
                            f"Missed wakeword on '{clip.id}' (max_wakeword_score="
                            f"{eval_result.features.get('max_wakeword_score')})."
                        ),
                        "evidence": {"max_wakeword_score": eval_result.features.get("max_wakeword_score")},
                        "candidate_bundles": [
                            {
                                "name": "relax_wakeword_threshold",
                                "overrides": {
                                    "wakeword_threshold": round(max(0.30, cur_w - 0.14), 4),
                                    "rms_min_energy": round(max(0.005, cur_r * 0.6), 5),
                                },
                            }
                        ],
                    }
                )
        return findings
