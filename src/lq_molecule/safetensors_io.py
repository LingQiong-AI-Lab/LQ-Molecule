"""Zero-pickle SafeTensors loader (uses official `safetensors` if installed, else mmap fallback)."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import torch

_ST_TO_TORCH_DTYPE = {
    "F32": torch.float32,
    "F64": torch.float64,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}


def load_safetensors(path: str | Path, device: str = "cpu") -> dict[str, torch.Tensor]:
    """Load a `.safetensors` file safely without pickle execution."""
    p = Path(path).resolve()
    try:
        from safetensors.torch import load_file  # type: ignore

        return load_file(str(p), device=device)
    except ImportError:
        pass

    with p.open("rb") as fh:
        header_len = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(header_len).decode("utf-8"))
        data_start = 8 + header_len

        state: dict[str, torch.Tensor] = {}
        for name, info in header.items():
            if name == "__metadata__":
                continue
            dtype = _ST_TO_TORCH_DTYPE[info["dtype"]]
            shape = tuple(info["shape"])
            begin, end = info["data_offsets"]
            nbytes = end - begin
            if nbytes == 0:
                t = torch.empty(shape, dtype=dtype)
            else:
                fh.seek(data_start + begin)
                buf = bytearray(nbytes)
                fh.readinto(buf)
                t = torch.frombuffer(buf, dtype=dtype).reshape(shape)
            if device != "cpu":
                t = t.to(device)
            state[name] = t
    return state
