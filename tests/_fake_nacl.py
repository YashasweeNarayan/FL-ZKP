"""TEST-ONLY stand-in for `nacl.public` (pynacl is not installable in the
authoring sandbox). Implements the same interface `crypto/mixnet.py` uses
-- PrivateKey.generate(), .public_key, SealedBox(key).encrypt/decrypt --
with the same 48-byte ciphertext expansion as libsodium's
crypto_box_seal (32-byte ephemeral X25519 key + 16-byte AEAD tag), built
from the `cryptography` package (X25519 + HKDF-SHA256 +
ChaCha20-Poly1305). It is NOT byte-compatible with libsodium and must
never be used outside tests: the real pipeline imports pynacl.

`install()` registers it only when the real pynacl is absent.
"""
import sys
import types

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

_RAW = dict(encoding=serialization.Encoding.Raw, format=serialization.PublicFormat.Raw)


class PublicKey:
    def __init__(self, raw: bytes):
        self._raw = raw

    def __bytes__(self):
        return self._raw


class PrivateKey:
    def __init__(self, sk: X25519PrivateKey):
        self._sk = sk
        self.public_key = PublicKey(sk.public_key().public_bytes(**_RAW))

    @staticmethod
    def generate():
        return PrivateKey(X25519PrivateKey.generate())


def _key(shared: bytes, epk: bytes, pk: bytes) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=b"fake-sealedbox" + epk + pk).derive(shared)


class SealedBox:
    def __init__(self, key):
        self._key = key

    def encrypt(self, plaintext: bytes) -> bytes:
        esk = X25519PrivateKey.generate()
        epk = esk.public_key().public_bytes(**_RAW)
        pk = bytes(self._key)
        k = _key(esk.exchange(X25519PublicKey.from_public_bytes(pk)), epk, pk)
        return epk + ChaCha20Poly1305(k).encrypt(b"\x00" * 12, plaintext, None)

    def decrypt(self, ciphertext: bytes) -> bytes:
        epk, body = ciphertext[:32], ciphertext[32:]
        pk = bytes(self._key.public_key)
        k = _key(self._key._sk.exchange(X25519PublicKey.from_public_bytes(epk)), epk, pk)
        return ChaCha20Poly1305(k).decrypt(b"\x00" * 12, body, None)


def install():
    try:
        import nacl.public  # noqa: F401
        return False
    except ImportError:
        pass
    nacl = types.ModuleType("nacl")
    public = types.ModuleType("nacl.public")
    secret = types.ModuleType("nacl.secret")
    public.PrivateKey, public.PublicKey, public.SealedBox = PrivateKey, PublicKey, SealedBox
    nacl.public, nacl.secret = public, secret
    sys.modules.update({"nacl": nacl, "nacl.public": public, "nacl.secret": secret})
    return True
