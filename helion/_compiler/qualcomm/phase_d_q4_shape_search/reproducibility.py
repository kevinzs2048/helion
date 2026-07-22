"""D-A3.4 reproducibility metadata (Tech Lead hard-gate #2)."""
from __future__ import annotations

import hashlib
import itertools
import json
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import torch  # noqa: E402
import torchao  # noqa: E402
from transformers import GPT2LMHeadModel  # noqa: E402

MODEL_ID = "openai-community/gpt2"
SHAPES = [(768, 2304), (768, 768), (768, 3072), (3072, 768)]
EPILOGUES = ["ascending", "descending", "fp64", "ascale_term"]


def model_fingerprint():
    m = GPT2LMHeadModel.from_pretrained(MODEL_ID).eval()
    h = hashlib.sha256()
    for name, p in sorted(m.state_dict().items()):
        h.update(name.encode())
        h.update(p.detach().to(torch.float32).contiguous().numpy().tobytes())
    return h.hexdigest()


def candidate_set_hash():
    # canonical ordering of the full 4^4 config space
    items = []
    for combo in itertools.product(EPILOGUES, repeat=len(SHAPES)):
        cfg = {f"{s[0]}x{s[1]}": e for s, e in zip(SHAPES, combo)}
        items.append(cfg)
    items.sort(key=lambda c: (sum(1 for v in c.values() if v != "ascending"),
                              json.dumps(c, sort_keys=True)))
    blob = json.dumps(items, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest(), len(items)


def main():
    cs_hash, n = candidate_set_hash()
    meta = {
        "torch_version": torch.__version__,
        "torchao_version": torchao.__version__,
        "numpy_version": __import__("numpy").__version__,
        "transformers_version": __import__("transformers").__version__,
        "blas_threads": {"OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                         "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
                         "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
                         "torch_num_threads": torch.get_num_threads()},
        "model_id": MODEL_ID,
        "model_state_sha256": model_fingerprint(),
        "candidate_set_sha256": cs_hash,
        "candidate_set_size": n,
        "shapes": [f"{s[0]}x{s[1]}" for s in SHAPES],
        "epilogues": EPILOGUES,
    }
    with open("/tmp/d_a34_meta.json", "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
