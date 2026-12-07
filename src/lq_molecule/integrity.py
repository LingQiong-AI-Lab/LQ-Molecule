"""Integrity pins for the LQ-molecule 1.0.0 release. No network access."""
from hashlib import sha256
from pathlib import Path

WEIGHT_SHA256 = "fddb0c55b27e8a1bc3c826f783cca60ae738b6161d328350fb0a0be94aded213"
CIF_SHA256 = "7240b17369ccfbbcc86e2d02dc8c9db59f46c32e0420f58889c6c121c60bfef0"
RDKIT_SHA256 = "2d6caced2d26c62015115a1d0a50f4106755a300e0c2a2d2b5c101c9038dcbcd"


def verify_file(path, expected):
    digest = sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Unexpected SHA-256 for {Path(path).name}")


def verified_dictionary(path):
    # Decode only the exact byte string we checked, even if the file changes.
    data = Path(path).read_bytes()
    if sha256(data).hexdigest() != RDKIT_SHA256:
        raise ValueError("Unexpected SHA-256 for the RDKit dictionary")
    return data
