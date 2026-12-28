"""Signing keys on the engine's key volume: ``<kid>.pem`` and ``<kid>.json`` per key.

The private key is PKCS #8 PEM, readable by its owner only. Each file is
written to a temporary name in the same directory, flushed and renamed into
place, so a crash leaves either the whole file or none. The metadata file is
written after the key, so a record never names a missing key; a key file
without a record (a crash between the two) is ignored and removed at load.
"""

from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from governor_identity_local.rotation import KeyRecord

__all__ = ["KeyStore", "KeyStoreError", "StoredKey"]

_KEY_SUFFIX = ".pem"
_RECORD_SUFFIX = ".json"
_TEMP_PREFIX = ".tmp-"


class KeyStoreError(Exception):
    """The key volume could not be read or written."""


@dataclass(frozen=True, slots=True)
class StoredKey:
    record: KeyRecord
    private_key: rsa.RSAPrivateKey


class KeyStore:
    """The signing keys in ``directory``, which must exist."""

    def __init__(self, directory: Path) -> None:
        if not directory.is_dir():
            raise KeyStoreError(f"key directory {directory} is not a directory")
        self._dir = directory

    def load(self) -> list[StoredKey]:
        try:
            names = sorted(p.name for p in self._dir.iterdir())
        except OSError as exc:
            raise KeyStoreError(f"cannot list {self._dir}: {exc}") from exc
        keys: list[StoredKey] = []
        for name in names:
            path = self._dir / name
            if name.startswith(_TEMP_PREFIX):
                self._unlink(path)
                continue
            if not name.endswith(_RECORD_SUFFIX):
                continue
            try:
                record = KeyRecord.model_validate_json(path.read_bytes())
                pem = (self._dir / f"{record.kid}{_KEY_SUFFIX}").read_bytes()
                key = serialization.load_pem_private_key(pem, password=None)
            except (OSError, ValueError) as exc:  # ValidationError is a ValueError
                raise KeyStoreError(f"cannot load signing key {name}: {exc}") from exc
            if not isinstance(key, rsa.RSAPrivateKey):
                raise KeyStoreError(f"signing key {name} is not an RSA key")
            if name != f"{record.kid}{_RECORD_SUFFIX}":
                raise KeyStoreError(f"{name} holds the record of key {record.kid}")
            keys.append(StoredKey(record, key))
        known = {k.record.kid for k in keys}
        for name in names:
            if name.endswith(_KEY_SUFFIX) and name.removesuffix(_KEY_SUFFIX) not in known:
                self._unlink(self._dir / name)
        return keys

    def add(self, record: KeyRecord, private_key: rsa.RSAPrivateKey) -> None:
        pem = private_key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
        self._write(f"{record.kid}{_KEY_SUFFIX}", pem)
        self._write(f"{record.kid}{_RECORD_SUFFIX}", record.model_dump_json().encode())

    def remove(self, kid: str) -> None:
        """Delete a key's record, then its key, so a crash leaves no record without a key."""
        self._unlink(self._dir / f"{kid}{_RECORD_SUFFIX}")
        self._unlink(self._dir / f"{kid}{_KEY_SUFFIX}")

    def _write(self, name: str, data: bytes) -> None:
        temp = self._dir / f"{_TEMP_PREFIX}{name}"
        try:
            fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "wb") as file:
                file.write(data)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temp, self._dir / name)
            dir_fd = os.open(self._dir, os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError as exc:
            with contextlib.suppress(OSError):
                temp.unlink()
            raise KeyStoreError(f"cannot write {name} in {self._dir}: {exc}") from exc

    def _unlink(self, path: Path) -> None:
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            raise KeyStoreError(f"cannot delete {path}: {exc}") from exc
