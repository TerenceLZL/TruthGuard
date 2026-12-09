import hashlib
import json
import os
import platform
import random
import sys
from pathlib import Path

import numpy as np


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def prediction_output(chain, phishing_probability):
    return {"chain": chain, "phishing_probability": phishing_probability,
            "predicted_label": int(phishing_probability >= 0.5)}


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def runtime_info():
    import importlib.metadata
    info = {"python": sys.version, "platform": platform.platform(), "cpu_count": os.cpu_count()}
    for package in ["numpy", "scipy", "scikit-learn", "torch", "torch-npu", "transformers"]:
        try:
            info[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            info[package] = None
    info["source_hashes"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in sorted(Path(__file__).parent.glob("*.py"))}
    return info


def select_device(name="auto"):
    import torch
    if name.startswith("npu"):
        import torch_npu  # noqa: F401; registers device backend
        if not torch.npu.is_available():
            raise RuntimeError("NPU requested but not available; inspect CANN/driver/torch_npu.")
        torch.npu.set_device(name)
        return torch.device(name)
    if name == "auto":
        # Never implicitly occupy an accelerator on a shared server.
        return torch.device("cpu")
    return torch.device(name)


def synchronize(device):
    import torch
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "npu":
        torch.npu.synchronize()
