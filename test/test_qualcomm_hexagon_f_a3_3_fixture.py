"""Phase F-A3.3 (fixture identity): the A-owned real-material fixture reproduces
the frozen F-B3 ground-truth content SHAs, bit-exact, from committed bytes alone.

The residency driver (next segment) must run the real GPT-2 layer-0 ``mlp.c_fc``
Q8 chain in ANY environment -- including one without torchao/transformers/the
checkpoint on disk. So the real material is materialized ONCE, in a torchao-
capable environment, by ``test/qualcomm_f_a3_fixtures/generate.py`` and committed
as opaque bytes alongside a manifest of their content SHAs and full provenance.

This test is the identity gate over that committed fixture. It is torchao-free:
it loads the committed blob / bias / activation envelope, hashes them, and
asserts each equals the frozen ground-truth value; then it drives the numeric
source of truth (:mod:`resident_q8_ref`) over exactly those committed bytes and
asserts the pre-bias and final results hash to the frozen golden. If any
committed byte drifts, or the packer/recipe stops reproducing the golden, this
test fails -- so the material the driver consumes is provably the real,
frozen-golden-producing GPT-2 layer-0 projection material.
"""

from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

import numpy as np

from helion._compiler.qualcomm.device import resident_q8_ref as rq8

_FIXTURE_DIR = Path(__file__).resolve().parent / "qualcomm_f_a3_fixtures"

# Frozen F-B3.1/F-B3.2 ground-truth content SHAs (Tech-Lead-approved freeze;
# reproduced A-independently from the cached checkpoint + torchao + the packer).
_FROZEN = {
    "blob": "3dd6ca66ad7da9cca1d0247093f1ca29bcbbb582affdb8ee6f6e187f867e209f",
    "bias": "d71a74a230d32edd0a3e2562ba65a4cbc8ca1d1ff918a5f53468b0d096ad0086",
    "envelope": "b58f209917e0c9d433aedac642a993304151d6e6b865201de60a405f3bd6f337",
    "pre_bias": "fa00950724fb110b0701f2ad7aa1ece51ef2c464abef1d2f0b21c015e26353fe",
    "final": "6c26bf5a9db3bfcdf380d4aec901242301acc86f287779135db1164765cfc00c",
}
_BLOB_NBYTES = 2433152
_BIAS_NBYTES = 3072 * 4
_ENVELOPE_NBYTES = 776
_M, _K, _N = 1, 768, 3072


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _content_sha(a: np.ndarray) -> str:
    return _sha(np.ascontiguousarray(a).tobytes(order="C"))


class TestFixtureMaterialIdentity(unittest.TestCase):
    """The committed real-material bytes hash to the frozen ground truth."""

    def setUp(self) -> None:
        self.manifest = json.loads(
            (_FIXTURE_DIR / "manifest.json").read_text())
        self.blob = (_FIXTURE_DIR / "cfc_blob.bin").read_bytes()
        self.bias = (_FIXTURE_DIR / "cfc_bias.bin").read_bytes()
        self.envelope = (_FIXTURE_DIR / "cfc_envelope.bin").read_bytes()

    def test_committed_bytes_have_frozen_lengths(self) -> None:
        self.assertEqual(len(self.blob), _BLOB_NBYTES)
        self.assertEqual(len(self.bias), _BIAS_NBYTES)
        self.assertEqual(len(self.envelope), _ENVELOPE_NBYTES)

    def test_committed_bytes_hash_to_frozen_ground_truth(self) -> None:
        self.assertEqual(_sha(self.blob), _FROZEN["blob"])
        self.assertEqual(_sha(self.bias), _FROZEN["bias"])
        self.assertEqual(_sha(self.envelope), _FROZEN["envelope"])

    def test_manifest_records_frozen_shas(self) -> None:
        shas = self.manifest["sha256"]
        for key, want in _FROZEN.items():
            self.assertEqual(shas[key], want, f"manifest {key} sha drift")

    def test_manifest_pins_real_model_provenance(self) -> None:
        prov = self.manifest["provenance"]
        self.assertEqual(prov["model_id"], "openai-community/gpt2")
        self.assertEqual(
            prov["model_revision"],
            "607a30d783dfa663caf39e06633721c8d4cfcd7e")
        self.assertEqual(
            prov["checkpoint_sha256"],
            "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707")
        self.assertEqual(prov["weight_state_key"],
                         "transformer.h.0.mlp.c_fc.weight")
        self.assertEqual(prov["bias_state_key"],
                         "transformer.h.0.mlp.c_fc.bias")


class TestFixtureReproducesFrozenGolden(unittest.TestCase):
    """Driving the numeric SOT over the committed bytes yields the frozen
    golden pre-bias and final -- torchao-free, from the fixture alone."""

    def setUp(self) -> None:
        self.blob = (_FIXTURE_DIR / "cfc_blob.bin").read_bytes()
        self.bias = np.frombuffer(
            (_FIXTURE_DIR / "cfc_bias.bin").read_bytes(), dtype=np.float32)
        env = (_FIXTURE_DIR / "cfc_envelope.bin").read_bytes()
        # envelope = act_u8 [M,K] (768B) + azp_u8 int32 (4B) + ascale f32 (4B).
        self.act_u8 = np.frombuffer(env[:_M * _K], dtype=np.uint8)
        self.in2 = env[_M * _K:]

    def test_pre_bias_matches_frozen_golden(self) -> None:
        pre = rq8.resident_q8_projection(
            self.act_u8, self.blob, self.in2, M=_M, N=_N, K=_K)
        self.assertEqual(_content_sha(pre), _FROZEN["pre_bias"])

    def test_final_matches_frozen_golden(self) -> None:
        pre = rq8.resident_q8_projection(
            self.act_u8, self.blob, self.in2, M=_M, N=_N, K=_K)
        final = rq8.resident_bias_add(pre, self.bias)
        self.assertEqual(_content_sha(final), _FROZEN["final"])


if __name__ == "__main__":
    unittest.main()
