"""Encryption at rest for patient data.

Transcripts, session state, evaluator summaries, clinician reviews and voice recordings are
all encrypted with Fernet (AES-128-CBC + HMAC-SHA256) before they touch disk.

Key source, in order:
  1. DATA_ENCRYPTION_KEY env var. Comma-separated keys are allowed for rotation: the first
     key encrypts, every key is tried for decryption. Generate one with
     `python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"`.
  2. A key file (DATA_KEY_FILE, default storage/data.key). If neither exists, one is created
     with owner-only permissions and a warning is logged. A key stored next to the data only
     protects against copies of the database or audio leaking on their own, so set
     DATA_ENCRYPTION_KEY from a secret manager for anything beyond local testing.

Losing the key makes every stored session unreadable, so back it up separately from the data.
"""
import logging
import os
import threading
from typing import List, Optional

from cryptography.fernet import Fernet, InvalidToken, MultiFernet

log = logging.getLogger("intake.crypto")

KEY_ENV = "DATA_ENCRYPTION_KEY"
KEY_FILE_ENV = "DATA_KEY_FILE"
DEFAULT_KEY_FILE = os.path.join("storage", "data.key")
ENCRYPTED_SUFFIX = ".enc"

_lock = threading.Lock()
_cipher: Optional[MultiFernet] = None

__all__ = [
    "InvalidToken", "ENCRYPTED_SUFFIX", "encrypt_bytes", "decrypt_bytes", "encrypt_text",
    "decrypt_text", "write_encrypted_file", "read_encrypted_file", "encrypt_file", "reset_keys",
]


def _parse_keys(raw: str) -> List[bytes]:
    keys = [k.strip().encode("ascii") for k in raw.split(",") if k.strip()]
    for k in keys:
        Fernet(k)  # raises ValueError on a malformed key, so a typo fails at startup
    return keys


def _load_or_create_key_file(path: str) -> List[bytes]:
    if os.path.exists(path):
        with open(path, "r", encoding="ascii") as f:
            return _parse_keys(f.read())
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    key = Fernet.generate_key()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="ascii") as f:
        f.write(key.decode("ascii") + "\n")
    log.warning(
        "%s is not set. Generated a data encryption key at %s. Back it up, and set %s from a "
        "secret store for anything beyond local testing.", KEY_ENV, path, KEY_ENV,
    )
    return [key]


def _get_cipher() -> MultiFernet:
    global _cipher
    if _cipher is None:
        with _lock:
            if _cipher is None:
                raw = os.environ.get(KEY_ENV, "").strip()
                if raw:
                    keys = _parse_keys(raw)
                else:
                    keys = _load_or_create_key_file(os.environ.get(KEY_FILE_ENV, DEFAULT_KEY_FILE))
                if not keys:
                    raise RuntimeError(f"No usable data encryption key in {KEY_ENV} or the key file.")
                _cipher = MultiFernet([Fernet(k) for k in keys])
    return _cipher


def reset_keys() -> None:
    """Forget the loaded key so the next call re-reads the environment (used by tests)."""
    global _cipher
    with _lock:
        _cipher = None


def encrypt_bytes(data: bytes) -> bytes:
    return _get_cipher().encrypt(data)


def decrypt_bytes(token: bytes) -> bytes:
    return _get_cipher().decrypt(token)


def encrypt_text(text: str) -> str:
    return encrypt_bytes(text.encode("utf-8")).decode("ascii")


def decrypt_text(token: str) -> str:
    return decrypt_bytes(token.encode("ascii")).decode("utf-8")


def write_encrypted_file(path: str, data: bytes) -> None:
    """Writes atomically so a crash never leaves a half-written recording behind."""
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(encrypt_bytes(data))
    os.replace(tmp, path)


def read_encrypted_file(path: str) -> bytes:
    with open(path, "rb") as f:
        return decrypt_bytes(f.read())


def encrypt_file(src: str, dst: str, remove_src: bool = True) -> None:
    with open(src, "rb") as f:
        write_encrypted_file(dst, f.read())
    if remove_src:
        os.remove(src)
