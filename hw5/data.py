"""Read canonical MNIST IDX files, verify hashes, and fix a stratified holdout."""

import gzip
import hashlib
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

BASE = Path(__file__).resolve().parent
MD5 = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}


def load_data(data_dir=None):
    candidates = [BASE / "data/MNIST/raw", BASE.parent / "hw1/data/MNIST/raw"]
    if data_dir is not None:
        candidates = [Path(data_dir)]
    raw = next((p for p in candidates if all((p / n).exists() for n in MD5)), None)
    if raw is None:
        raise FileNotFoundError(
            "Place the four canonical MNIST *.gz files in hw5/data/MNIST/raw, "
            "or pass --data-dir pointing to their directory. No implicit downloads."
        )
    arrays, checksums = {}, {}
    for name, expected in MD5.items():
        compressed = (raw / name).read_bytes()
        digest = hashlib.md5(compressed).hexdigest()
        if digest != expected:
            raise ValueError(f"MNIST checksum mismatch: {name}")
        checksums[name] = digest
        buf = gzip.decompress(compressed)
        is_image = "images" in name
        magic, size = np.frombuffer(buf, dtype=">u4", count=2)
        if magic != (2051 if is_image else 2049):
            raise ValueError(f"Invalid IDX header: {name}")
        values = np.frombuffer(buf, dtype=np.uint8, offset=16 if is_image else 8).copy()
        if is_image:
            if tuple(np.frombuffer(buf, dtype=">u4", count=2, offset=8)) != (28, 28):
                raise ValueError(f"Invalid image dimensions: {name}")
            values = values.reshape(int(size), 1, 28, 28)
        elif len(values) != size:
            raise ValueError(f"Invalid label count: {name}")
        arrays[name] = values
    x = arrays["train-images-idx3-ubyte.gz"].astype(np.float32) / 255.0
    y = arrays["train-labels-idx1-ubyte.gz"].astype(np.int64)
    xt = arrays["t10k-images-idx3-ubyte.gz"].astype(np.float32) / 255.0
    yt = arrays["t10k-labels-idx1-ubyte.gz"].astype(np.int64)
    assert x.shape == (60000, 1, 28, 28) and xt.shape == (10000, 1, 28, 28)
    assert y.shape == (60000,) and yt.shape == (10000,)
    tr, va = train_test_split(np.arange(60000), test_size=6000, stratify=y, random_state=42)
    metadata = {
        "split_seed": 42, "n_train": len(tr), "n_val": len(va), "n_test": len(yt),
        "train_index_sha256": hashlib.sha256(tr.astype("<i8").tobytes()).hexdigest(),
        "val_index_sha256": hashlib.sha256(va.astype("<i8").tobytes()).hexdigest(),
        "source_md5": checksums,
        "class_counts": {"train": np.bincount(y[tr]).tolist(),
                         "val": np.bincount(y[va]).tolist(), "test": np.bincount(yt).tolist()},
    }
    return (x[tr], y[tr], x[va], y[va], xt, yt), metadata
