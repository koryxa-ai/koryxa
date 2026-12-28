"""Internal typed canonical SHA-256 hashing for pandas DataFrames (format v2).

Preserves native 64-bit integer precision (no float64 truncation on large IDs),
distinguishes missing values from empty strings via an explicit null mask, and
uses injective escaping on text values to eliminate delimiter collisions.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd


def _escape_text_cell(val: str) -> str:
    return val.replace("\x1e", "\x1e\x1e").replace("\x1f", "\x1e\x1f")


def dataframe_sha256(df: pd.DataFrame) -> str:
    """Typed canonical SHA-256 fingerprint covering schema, index, missingness, and values."""
    h = hashlib.sha256()
    h.update(b"KORYXA_DF_HASH_V2\x00")
    header = json.dumps(
        {
            "columns": [repr(c) for c in df.columns],
            "dtypes": [str(dt) for dt in df.dtypes],
            "shape": list(df.shape),
        },
        sort_keys=True,
    ).encode("utf-8")
    h.update(header)
    h.update(b"\x00IDX\x00")
    if isinstance(df.index, pd.RangeIndex):
        h.update(f"RangeIndex:{df.index.start}:{df.index.stop}:{df.index.step}".encode())
    else:
        for idx_val in df.index:
            encoded = f"{type(idx_val).__name__}:{idx_val!r}".encode()
            h.update(f"{len(encoded)}:".encode() + encoded)

    for col in df.columns:
        s = df[col]
        col_hdr = f"{col!r}|{s.dtype}".encode()
        h.update(b"\x00COL\x00" + col_hdr + b"\x00")
        na_mask = pd.isna(s).to_numpy(dtype=np.uint8)
        h.update(na_mask.tobytes())
        h.update(b"\x00VAL\x00")
        if pd.api.types.is_bool_dtype(s.dtype):
            arr_b = s.fillna(False).to_numpy(dtype=np.uint8)
            h.update(b"B:" + arr_b.tobytes())
        elif pd.api.types.is_unsigned_integer_dtype(s.dtype):
            arr_u = s.fillna(0).to_numpy(dtype=np.uint64)
            h.update(b"U64:" + arr_u.tobytes())
        elif pd.api.types.is_integer_dtype(s.dtype):
            arr_i = s.fillna(0).to_numpy(dtype=np.int64)
            h.update(b"I64:" + arr_i.tobytes())
        elif pd.api.types.is_numeric_dtype(s.dtype):
            arr_f = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64)
            arr_f = np.where(na_mask.astype(bool), 0.0, arr_f)
            arr_f = np.where(arr_f == 0.0, 0.0, arr_f)  # normalize -0.0 to +0.0
            h.update(b"F64:" + arr_f.tobytes())
        elif isinstance(s.dtype, pd.StringDtype):
            # Vectorized injective escaping for dedicated string dtypes; na_mask separates NA from ""
            vals_str = s.fillna("").astype(str)
            escaped = (
                vals_str.str.replace("\x1e", "\x1e\x1e", regex=False)
                .str.replace("\x1f", "\x1e\x1f", regex=False)
                .tolist()
            )
            joined = "\x1f".join(escaped).encode("utf-8")
            h.update(b"STR:" + f"{len(joined)}:".encode() + joined)
        else:
            # General object / datetime / mixed-type columns: encode exact Python type + escaped repr
            raw_items = s.tolist()
            parts: list[str] = []
            for is_na, item in zip(na_mask, raw_items, strict=True):
                if is_na:
                    parts.append("")
                else:
                    parts.append(_escape_text_cell(f"{type(item).__name__}:{item}"))
            joined = "\x1f".join(parts).encode("utf-8")
            h.update(b"OBJ:" + f"{len(joined)}:".encode() + joined)
    return h.hexdigest()
