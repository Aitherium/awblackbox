"""awblackbox.receipts — Canonical SHA-256 + Ed25519 Signed Flight Receipts.

Honesty rules:
1. Canonical SHA-256 covers the ENTIRE scrubbed payload, never a count or summary.
2. Zero-media invariant is verified before hashing and during verification.
3. Never fake a signature: `signed: bool` is True ONLY when a real Ed25519
   signature was computed via `awseal`, `cryptography`, or `PyNaCl` with a real
   private key. Without a key or Ed25519 backend, the receipt is emitted as an
   explicitly unsigned digest receipt (`signed=False`, `algorithm="sha256-unsigned"`).
4. `verify_receipt()` reports independent answers (`content_ok`, `signature_ok`,
   `zero_media_ok`, `key_trusted`) instead of hiding causes behind one boolean.
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import os
import shutil
import subprocess
import tempfile
import time
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .ring import find_media_violations, scrub_media_payload

RECEIPT_SCHEMA_VERSION = "awblackbox.receipt/1"
DEFAULT_KEY_PATH = Path.home() / ".aither" / "awseal" / "signing.key"
KEY_PATH_ENV = "AWBLACKBOX_KEY_PATH"
AWSEAL_KEY_ENV = "AWSEAL_KEY_PATH"

try:
    from cryptography.hazmat.primitives import serialization as _crypto_ser
    from cryptography.hazmat.primitives.asymmetric.ed25519 import (
        Ed25519PrivateKey as _CryptoEd25519Private,
    )
    from cryptography.hazmat.primitives.asymmetric.ed25519 import (
        Ed25519PublicKey as _CryptoEd25519Public,
    )

    _HAVE_CRYPTOGRAPHY = True
except ImportError:
    _HAVE_CRYPTOGRAPHY = False

try:
    import nacl.signing as _nacl_signing

    _HAVE_PYNACL = True
except ImportError:
    _HAVE_PYNACL = False

try:
    import awseal as _awseal_lib

    _HAVE_AWSEAL_LIB = True
except ImportError:
    _HAVE_AWSEAL_LIB = False


class ReceiptError(RuntimeError):
    """Raised when signing key generation or explicit signing requirements fail."""


def _write_secret_file(target: Path, data: bytes, *, overwrite: bool) -> None:
    """Write secret key bytes with 0600 permissions atomically, refusing symlinks."""
    if target.is_symlink():
        raise ReceiptError(f"refusing to write signing key through symlink: {target}")
    if overwrite:
        fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=str(target.parent))
        try:
            try:
                os.chmod(tmp_name, 0o600)
            except OSError as exc:
                warnings.warn(
                    f"could not chmod 0600 on {target}: {exc}", RuntimeWarning, stacklevel=3
                )
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, target)
        except Exception:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)
            raise
    else:
        try:
            fd = os.open(str(target), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError as exc:
            raise ReceiptError(
                f"{target} already exists — pass overwrite=True only if you intend to rotate keys"
            ) from exc
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        try:
            os.chmod(target, 0o600)
        except OSError as exc:
            warnings.warn(f"could not chmod 0600 on {target}: {exc}", RuntimeWarning, stacklevel=3)


def canonical_json_bytes(payload: Any) -> bytes:
    """Deterministic UTF-8 canonical JSON byte representation shared by signer and verifier."""
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def sha256_canonical(payload: Any) -> str:
    """Return 64-char lowercase hex SHA-256 over the canonical JSON encoding of `payload`."""
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def signing_backend_info() -> Dict[str, Any]:
    """Report which Ed25519 signing backends are available in the current environment."""
    awseal_cli = shutil.which("awseal")
    in_process_backends: List[str] = []
    if _HAVE_AWSEAL_LIB:
        in_process_backends.append("awseal")
    if _HAVE_CRYPTOGRAPHY:
        in_process_backends.append("cryptography")
    if _HAVE_PYNACL:
        in_process_backends.append("pynacl")
    backends = list(in_process_backends)
    if awseal_cli:
        backends.append("awseal-cli")
    return {
        "ed25519_available": bool(in_process_backends),
        "awseal_lib": _HAVE_AWSEAL_LIB,
        "awseal_cli": awseal_cli or "",
        "cryptography": _HAVE_CRYPTOGRAPHY,
        "pynacl": _HAVE_PYNACL,
        "preferred_backend": in_process_backends[0] if in_process_backends else "digest-only",
        "backends": backends,
    }


def _resolve_key_path(key_path: Optional[Path]) -> Optional[Path]:
    if key_path is not None:
        return Path(key_path).expanduser()
    for env_name in (KEY_PATH_ENV, AWSEAL_KEY_ENV):
        raw = os.environ.get(env_name, "").strip()
        if raw:
            return Path(raw).expanduser()
    return None


def generate_ed25519_keypair(
    path: Optional[Path] = None,
    *,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Generate a new Ed25519 private key file (PKCS8 PEM or raw hex for PyNaCl)."""
    target = Path(path or DEFAULT_KEY_PATH).expanduser()
    if target.is_symlink():
        raise ReceiptError(f"refusing to write signing key through symlink: {target}")
    if target.exists() and not overwrite:
        raise ReceiptError(
            f"{target} already exists — pass overwrite=True only if you intend to rotate keys"
        )
    target.parent.mkdir(parents=True, exist_ok=True)

    if _HAVE_AWSEAL_LIB and hasattr(_awseal_lib, "keygen"):
        _awseal_lib.keygen(target, overwrite=overwrite)
        priv = _awseal_lib.load_private_key(target)
        pub_hex = _awseal_lib.public_key_hex(priv)
        return {
            "ok": True,
            "private_key_path": str(target),
            "public_key": pub_hex,
            "backend": "awseal",
        }

    if _HAVE_CRYPTOGRAPHY:
        priv = _CryptoEd25519Private.generate()
        pem = priv.private_bytes(
            encoding=_crypto_ser.Encoding.PEM,
            format=_crypto_ser.PrivateFormat.PKCS8,
            encryption_algorithm=_crypto_ser.NoEncryption(),
        )
        _write_secret_file(target, pem, overwrite=overwrite)
        pub_hex = priv.public_key().public_bytes(
            encoding=_crypto_ser.Encoding.Raw,
            format=_crypto_ser.PublicFormat.Raw,
        ).hex()
        return {
            "ok": True,
            "private_key_path": str(target),
            "public_key": pub_hex,
            "backend": "cryptography",
        }

    if _HAVE_PYNACL:
        sk = _nacl_signing.SigningKey.generate()
        _write_secret_file(target, (bytes(sk).hex() + "\n").encode("utf-8"), overwrite=overwrite)
        pub_hex = bytes(sk.verify_key).hex()
        return {
            "ok": True,
            "private_key_path": str(target),
            "public_key": pub_hex,
            "backend": "pynacl",
        }

    raise ReceiptError(
        "No Ed25519 backend installed (install `cryptography`, `PyNaCl`, or `awseal`)"
    )


def _ed25519_sign_bytes(
    data: bytes,
    *,
    key_path: Optional[Path] = None,
    private_key_pem: Optional[bytes] = None,
) -> Optional[Tuple[str, str, str]]:
    """Sign `data` with a real Ed25519 private key.

    Returns `(public_key_hex, signature_hex, backend_name)` or `None` if no key
    or Ed25519 backend is available. Never invents a default key.
    """
    if private_key_pem is not None:
        if _HAVE_CRYPTOGRAPHY:
            priv = _crypto_ser.load_pem_private_key(private_key_pem, password=None)
            if not isinstance(priv, _CryptoEd25519Private):
                raise ReceiptError("provided PEM key is not an Ed25519 private key")
            pub_hex = priv.public_key().public_bytes(
                encoding=_crypto_ser.Encoding.Raw,
                format=_crypto_ser.PublicFormat.Raw,
            ).hex()
            sig_hex = priv.sign(data).hex()
            return pub_hex, sig_hex, "cryptography"
        return None

    resolved = _resolve_key_path(key_path)
    if resolved is None or not resolved.is_file():
        return None

    if _HAVE_AWSEAL_LIB:
        try:
            priv = _awseal_lib.load_private_key(resolved)
            pub_hex = _awseal_lib.public_key_hex(priv)
            sig_hex = priv.sign(data).hex()
            return pub_hex, sig_hex, "awseal"
        except Exception:
            pass

    if _HAVE_CRYPTOGRAPHY:
        raw_bytes = resolved.read_bytes()
        if b"BEGIN" in raw_bytes:
            priv = _crypto_ser.load_pem_private_key(raw_bytes, password=None)
            if not isinstance(priv, _CryptoEd25519Private):
                raise ReceiptError(f"{resolved} is not an Ed25519 private key")
        else:
            seed = bytes.fromhex(raw_bytes.decode("utf-8").strip())
            priv = _CryptoEd25519Private.from_private_bytes(seed)
        pub_hex = priv.public_key().public_bytes(
            encoding=_crypto_ser.Encoding.Raw,
            format=_crypto_ser.PublicFormat.Raw,
        ).hex()
        sig_hex = priv.sign(data).hex()
        return pub_hex, sig_hex, "cryptography"

    if _HAVE_PYNACL:
        raw_txt = resolved.read_text(encoding="utf-8").strip()
        if "BEGIN" not in raw_txt:
            sk = _nacl_signing.SigningKey(bytes.fromhex(raw_txt))
            return bytes(sk.verify_key).hex(), sk.sign(data).signature.hex(), "pynacl"

    return None


def _ed25519_verify_bytes(data: bytes, public_key_hex: str, signature_hex: str) -> Tuple[bool, str]:
    """Verify an Ed25519 signature over `data`. Returns `(ok, error_message)`."""
    try:
        pub_raw = bytes.fromhex(str(public_key_hex or "").strip())
        sig_raw = bytes.fromhex(str(signature_hex or "").strip())
    except ValueError:
        return False, "public_key or signature is not valid hex"
    if len(pub_raw) != 32:
        return False, f"invalid Ed25519 public key length ({len(pub_raw)} bytes, expected 32)"
    if len(sig_raw) != 64:
        return False, f"invalid Ed25519 signature length ({len(sig_raw)} bytes, expected 64)"

    if _HAVE_AWSEAL_LIB:
        try:
            pub = _awseal_lib.load_public_key(public_key_hex)
            pub.verify(sig_raw, data)
            return True, ""
        except Exception as exc:
            return False, f"Ed25519 signature verification failed ({type(exc).__name__})"

    if _HAVE_CRYPTOGRAPHY:
        try:
            pub = _CryptoEd25519Public.from_public_bytes(pub_raw)
            pub.verify(sig_raw, data)
            return True, ""
        except Exception as exc:
            return False, f"Ed25519 signature verification failed ({type(exc).__name__})"

    if _HAVE_PYNACL:
        try:
            vk = _nacl_signing.VerifyKey(pub_raw)
            vk.verify(data, sig_raw)
            return True, ""
        except Exception as exc:
            return False, f"Ed25519 signature verification failed ({type(exc).__name__})"

    return False, "no Ed25519 verification backend installed (install `cryptography` or `PyNaCl`)"


@dataclass
class FlightReceipt:
    """Canonical SHA-256 + optional Ed25519 signed zero-video flight receipt."""

    schema_version: str
    receipt_id: str
    created_at: str
    subject_kind: str
    subject_id: str
    adapter: str
    zero_media_verified: bool
    content_sha256: str
    payload: Dict[str, Any]
    signed: bool
    algorithm: str
    signer_backend: str
    public_key: str = ""
    signature: str = ""
    note: str = ""

    def signed_envelope(self) -> Dict[str, Any]:
        """Exact header + content digest bytes signed by Ed25519."""
        return {
            "schema_version": self.schema_version,
            "receipt_id": self.receipt_id,
            "created_at": self.created_at,
            "subject_kind": self.subject_kind,
            "subject_id": self.subject_id,
            "adapter": self.adapter,
            "zero_media_verified": bool(self.zero_media_verified),
            "content_sha256": self.content_sha256,
        }

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "schema_version": self.schema_version,
            "receipt_id": self.receipt_id,
            "created_at": self.created_at,
            "subject_kind": self.subject_kind,
            "subject_id": self.subject_id,
            "adapter": self.adapter,
            "zero_media_verified": bool(self.zero_media_verified),
            "content_sha256": self.content_sha256,
            "payload": self.payload,
            "signed": bool(self.signed),
            "algorithm": self.algorithm,
            "signer_backend": self.signer_backend,
            "public_key": self.public_key,
            "signature": self.signature,
        }
        if self.note:
            out["note"] = self.note
        return out

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> FlightReceipt:
        if not isinstance(data, dict):
            raise ReceiptError("receipt must be a JSON object")
        raw_payload = data.get("payload")
        if not isinstance(raw_payload, dict):
            raise ReceiptError("receipt 'payload' must be a JSON object")
        raw_zmv = data.get("zero_media_verified", False)
        raw_signed = data.get("signed", False)
        if not isinstance(raw_zmv, bool):
            raise ReceiptError("receipt 'zero_media_verified' must be a boolean")
        if not isinstance(raw_signed, bool):
            raise ReceiptError("receipt 'signed' must be a boolean")
        return cls(
            schema_version=str(data.get("schema_version") or ""),
            receipt_id=str(data.get("receipt_id") or ""),
            created_at=str(data.get("created_at") or ""),
            subject_kind=str(data.get("subject_kind") or ""),
            subject_id=str(data.get("subject_id") or ""),
            adapter=str(data.get("adapter") or "generic"),
            zero_media_verified=raw_zmv,
            content_sha256=str(data.get("content_sha256") or ""),
            payload=dict(raw_payload),
            signed=raw_signed,
            algorithm=str(data.get("algorithm") or ""),
            signer_backend=str(data.get("signer_backend") or ""),
            public_key=str(data.get("public_key") or ""),
            signature=str(data.get("signature") or ""),
            note=str(data.get("note") or ""),
        )


def create_receipt(
    payload: Dict[str, Any],
    *,
    subject_kind: str = "incident_clip",
    subject_id: str = "",
    adapter: str = "generic",
    key_path: Optional[Path] = None,
    private_key_pem: Optional[bytes] = None,
    require_signed: bool = False,
    sign: bool = True,
) -> FlightReceipt:
    """Create a canonical SHA-256 flight receipt, signing with Ed25519 when a key is available.

    Strictly scrubs raw media from `payload` before hashing so receipts can never
    seal raw video frames, PCM audio, or secrets. Sets `signed=False` honestly
    when no key or Ed25519 backend is present (raises ReceiptError if `require_signed=True`).
    """
    if not isinstance(payload, dict):
        raise ReceiptError("receipt payload must be a dict")
    scrubbed = scrub_media_payload(payload)
    if not isinstance(scrubbed, dict):
        scrubbed = {}
    violations = find_media_violations(scrubbed)
    if violations:
        raise ReceiptError(f"payload failed zero-media verification: {violations[:3]}")

    sid = str(subject_id or scrubbed.get("id") or scrubbed.get("clip_id") or f"subj_{int(time.time())}")
    adp = str(adapter or scrubbed.get("adapter") or "generic")
    digest = sha256_canonical(scrubbed)
    created = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    rcpt_id = f"rcpt_{digest[:16]}"

    receipt = FlightReceipt(
        schema_version=RECEIPT_SCHEMA_VERSION,
        receipt_id=rcpt_id,
        created_at=created,
        subject_kind=str(subject_kind or "incident_clip"),
        subject_id=sid,
        adapter=adp,
        zero_media_verified=True,
        content_sha256=digest,
        payload=scrubbed,
        signed=False,
        algorithm="sha256-unsigned",
        signer_backend="digest-only",
    )

    if sign:
        sig_out = _ed25519_sign_bytes(
            canonical_json_bytes(receipt.signed_envelope()),
            key_path=key_path,
            private_key_pem=private_key_pem,
        )
        if sig_out is not None:
            pub_hex, sig_hex, backend = sig_out
            receipt.signed = True
            receipt.algorithm = "ed25519"
            receipt.signer_backend = backend
            receipt.public_key = pub_hex
            receipt.signature = sig_hex
            return receipt
        if require_signed:
            raise ReceiptError(
                "require_signed=True but no Ed25519 private key or signing backend was available"
            )
        receipt.note = "unsigned digest-only receipt (no Ed25519 key or backend available)"
    else:
        receipt.note = "unsigned digest-only receipt (signing explicitly disabled)"

    return receipt


#: Alias for callers expecting `sign_receipt(...)` naming symmetry with `verify_receipt(...)`.
sign_receipt = create_receipt


def verify_receipt(
    receipt: Any,
    *,
    expect_key: Optional[str] = None,
    require_signed: bool = False,
    external_payload: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Verify a FlightReceipt's schema, zero-media purity, SHA-256 content digest, and Ed25519 signature."""
    errors: List[str] = []
    if isinstance(receipt, FlightReceipt):
        rec = receipt
    elif isinstance(receipt, dict):
        try:
            rec = FlightReceipt.from_dict(receipt)
        except ReceiptError as exc:
            return {
                "ok": False,
                "schema_ok": False,
                "zero_media_ok": False,
                "content_ok": False,
                "signed": False,
                "signature_ok": None,
                "key_trusted": None,
                "algorithm": "",
                "public_key": "",
                "content_sha256": "",
                "computed_sha256": "",
                "subject_id": "",
                "subject_kind": "",
                "errors": [str(exc)],
            }
    else:
        return {
            "ok": False,
            "schema_ok": False,
            "zero_media_ok": False,
            "content_ok": False,
            "signed": False,
            "signature_ok": None,
            "key_trusted": None,
            "algorithm": "",
            "public_key": "",
            "content_sha256": "",
            "computed_sha256": "",
            "subject_id": "",
            "subject_kind": "",
            "errors": ["receipt must be a FlightReceipt or dict"],
        }

    digest_lower = rec.content_sha256.strip().lower()
    valid_digest_hex = len(digest_lower) == 64 and all(
        c in "0123456789abcdef" for c in digest_lower
    )
    schema_ok = rec.schema_version == RECEIPT_SCHEMA_VERSION and valid_digest_hex
    if rec.schema_version != RECEIPT_SCHEMA_VERSION:
        errors.append(
            f"unsupported receipt schema_version {rec.schema_version!r} (expected {RECEIPT_SCHEMA_VERSION!r})"
        )
    if not valid_digest_hex:
        errors.append("missing or malformed content_sha256")

    target_payload = external_payload if external_payload is not None else rec.payload
    media_violations = find_media_violations(target_payload)
    zero_media_ok = (len(media_violations) == 0) and bool(rec.zero_media_verified)
    if media_violations:
        errors.append(f"zero-media violation: {media_violations[0]}")
    if not rec.zero_media_verified:
        errors.append("receipt does not assert zero_media_verified=true")

    computed_sha256 = sha256_canonical(target_payload) if isinstance(target_payload, dict) else ""
    content_ok = (
        bool(computed_sha256)
        and valid_digest_hex
        and hmac.compare_digest(computed_sha256, digest_lower)
    )
    if not content_ok:
        errors.append("content_sha256 mismatch (payload was modified after receipt creation)")

    signature_ok: Optional[bool] = None
    key_trusted: Optional[bool] = None
    expected_norm = expect_key.strip().lower() if expect_key is not None else None

    if rec.signed:
        if rec.algorithm != "ed25519":
            signature_ok = False
            errors.append(f"unsupported signature algorithm {rec.algorithm!r}")
        elif not rec.public_key or not rec.signature:
            signature_ok = False
            errors.append("signed=true receipt missing public_key or signature")
        else:
            sig_ok, sig_err = _ed25519_verify_bytes(
                canonical_json_bytes(rec.signed_envelope()),
                rec.public_key,
                rec.signature,
            )
            signature_ok = sig_ok
            if not sig_ok:
                errors.append(sig_err)
        if expected_norm is not None:
            key_trusted = hmac.compare_digest(rec.public_key.strip().lower(), expected_norm)
            if not key_trusted:
                errors.append("signer public_key does not match expected trusted key")
    else:
        if rec.signature:
            errors.append("unsigned receipt unexpectedly carries non-empty signature field")
        if require_signed:
            errors.append("receipt is unsigned (signed=false) but require_signed=true")
        if expected_norm is not None:
            key_trusted = False
            errors.append("receipt is unsigned (signed=false) so expect_key cannot be satisfied")

    ok = bool(
        schema_ok
        and zero_media_ok
        and content_ok
        and (not errors)
        and (signature_ok is True if rec.signed else not require_signed)
        and (key_trusted is not False)
    )
    return {
        "ok": ok,
        "schema_ok": schema_ok,
        "zero_media_ok": zero_media_ok,
        "content_ok": content_ok,
        "signed": rec.signed,
        "signature_ok": signature_ok,
        "key_trusted": key_trusted,
        "algorithm": rec.algorithm,
        "signer_backend": rec.signer_backend,
        "public_key": rec.public_key,
        "content_sha256": rec.content_sha256,
        "computed_sha256": computed_sha256,
        "subject_id": rec.subject_id,
        "subject_kind": rec.subject_kind,
        "errors": errors,
    }


def write_receipt(receipt: FlightReceipt, path: Path) -> Path:
    """Atomically write a FlightReceipt JSON document to disk."""
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(receipt.to_dict(), indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target)
    except Exception:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise
    return target


def load_receipt(path: Path) -> FlightReceipt:
    """Load and parse a FlightReceipt JSON document from disk."""
    target = Path(path).expanduser()
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ReceiptError(f"cannot read receipt {target}: {exc}") from exc
    return FlightReceipt.from_dict(raw)


def seal_directory_with_awseal(
    directory: Path,
    *,
    key_path: Optional[Path] = None,
    subject: str = "",
) -> Dict[str, Any]:
    """Optional integration helper: seal an incident clip directory with `awseal` lib or CLI."""
    root = Path(directory).expanduser()
    if _HAVE_AWSEAL_LIB:
        try:
            seal = _awseal_lib.sign(root, key_path=key_path, subject=subject or root.name)
            written = _awseal_lib.write(seal, root)
            return {
                "ok": True,
                "backend": "awseal",
                "seal_path": str(written),
                "public_key": seal.public_key,
                "tree_digest": seal.tree_digest,
            }
        except Exception as exc:
            return {"ok": False, "backend": "awseal", "error": str(exc)}
    awseal_bin = shutil.which("awseal")
    if awseal_bin:
        cmd = [awseal_bin, "sign", str(root)]
        if key_path is not None:
            cmd.extend(["--key-path", str(key_path)])
        if subject:
            cmd.extend(["--subject", subject])
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0:
            return {"ok": True, "backend": "awseal-cli", "output": proc.stdout.strip()}
        return {"ok": False, "backend": "awseal-cli", "error": (proc.stderr or proc.stdout).strip()}
    return {"ok": False, "backend": "none", "error": "awseal library and CLI are not available"}
