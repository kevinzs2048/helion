"""M4.4 judge-3 harness: three board paths, per-operation comparison policy.

Runs PATH_SLOW, PATH_FAST_FAKE and a real-HVX PATH_FAST on the SAME board, same
inputs, same ABI and same codegen flags. Order matters: fake-fast validates the
split/index/tail skeleton at bitwise-zero residual BEFORE real HVX introduces
per-instruction behaviour, so a later divergence is attributable to an
instruction rather than to the harness.

**Two policies, chosen by operation -- never one global tolerance.**

``BIT_EXACT``
    slow vs fast_fake (every dtype), and every integer path. Integer HVX has no
    rounding, so anything other than byte-identical is a bug.

``FP32_V73_QF32``
    fp32 true-HVX vs slow on v73 only. v73 has no IEEE fp32 vector add: both
    ``Q6_Vsf_vadd_VsfVsf`` and ``Q6_Vqf32_equals_Vsf`` are v79+, so the only
    compilable path is ``v2.qf32 = vadd(v0.sf,v1.sf)`` followed by
    ``v3.sf = v2.qf32`` (confirmed in the disassembly). qf32 carries fewer
    mantissa bits than IEEE fp32, so the vector region differs by a bounded
    amount while the scalar tail (``sfadd``) is exact -- which is exactly why
    sizes with zero vector iterations match bitwise and larger ones do not.
    The envelope is FIXED here, decided in advance, and must not be widened
    after a rerun.

``*_BUGGY`` kernels are NEGATIVE CONTROLS and live only in this fixture, never
in the production generator: a judge that has never rejected anything is not
evidence that the others passed.

Scope of this round: ordinary finite values only. NaN, Inf and subnormals are
deliberately excluded and are NOT covered by the envelope below.
"""

from __future__ import annotations

import math
import struct
import uuid
from dataclasses import dataclass
from pathlib import Path

# 128B HVX vector: 32 fp32 lanes, or 128 uint8 lanes.
FP32_LANES = 32
U8_LANES = 128

# --- comparison policies -----------------------------------------------------
BIT_EXACT = "bit_exact"
FP32_V73_QF32 = "fp32_v73_qf32"

# FIXED envelope for fp32 true-HVX on v73. Both conditions must hold; this is
# the pre-declared bound, not something fitted to a measurement.
FP32_MAX_ULP = 64
FP32_ABS_TERM = 5e-7
FP32_REL_TERM = 5e-6

# ---------------------------------------------------------------- fp32 kernels
_FP32_SLOW = """/* PATH_SLOW: scalar, block-serial. The golden reference. */
void helion_add(const float* in0, const float* in1, float* out0, int n){
    for (int i = 0; i < n; ++i) out0[i] = in0[i] + in1[i];
}
"""

_FP32_FAST_FAKE = """/* PATH_FAST_FAKE: HVX skeleton (vector loop + scalar tail), SCALAR body --
 * verifies the split/index/tail arithmetic at bitwise-zero residual. */
void helion_add(const float* in0, const float* in1, float* out0, int n){
    const int L = 32;
    const int nv = n / L, tail = n % L;
    for (int v = 0; v < nv; ++v)
        for (int j = 0; j < L; ++j) { int i = v*L + j; out0[i] = in0[i] + in1[i]; }
    for (int j = 0; j < tail; ++j) { int i = nv*L + j; out0[i] = in0[i] + in1[i]; }
}
"""

_FP32_FAST = """/* PATH_FAST: real HVX via the qf32 intermediate (v73 has no IEEE sf vadd). */
#include <hexagon_types.h>
#include <hexagon_protos.h>
void helion_add(const float* in0, const float* in1, float* out0, int n){
    const int L = 32;
    const int nv = n / L, tail = n % L;
    for (int v = 0; v < nv; ++v){
        HVX_Vector va = *(const HVX_UVector*)(in0 + v*L);
        HVX_Vector vb = *(const HVX_UVector*)(in1 + v*L);
        *(HVX_UVector*)(out0 + v*L) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(va, vb));
    }
    for (int j = 0; j < tail; ++j) { int i = nv*L + j; out0[i] = in0[i] + in1[i]; }
}
"""

_FP32_BUGGY = """/* NEGATIVE CONTROL (fixture only): one element skips the add entirely, an
 * error far outside the qf32 envelope, so the judge must still reject. */
#include <hexagon_types.h>
#include <hexagon_protos.h>
void helion_add(const float* in0, const float* in1, float* out0, int n){
    const int L = 32;
    const int nv = n / L, tail = n % L;
    for (int v = 0; v < nv; ++v){
        HVX_Vector va = *(const HVX_UVector*)(in0 + v*L);
        HVX_Vector vb = *(const HVX_UVector*)(in1 + v*L);
        *(HVX_UVector*)(out0 + v*L) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(va, vb));
    }
    for (int j = 0; j < tail; ++j) { int i = nv*L + j; out0[i] = in0[i] + in1[i]; }
    out0[n/2] = in0[n/2];   /* deliberate: the add is skipped here */
}
"""

FP32_ADAPTER = """#include "helion_hexagon_abi.h"
void helion_add(const float*, const float*, float*, int);
int helion_kernel_entry(int mode,int M,int N,int K,float eps,
    const unsigned char* in0,int in0Len,const unsigned char* in1,int in1Len,
    const unsigned char* in2,int in2Len,unsigned char* out0,int out0Len){
    (void)mode;(void)N;(void)K;(void)eps;(void)in2;(void)in2Len;
    if(in0Len < M*4 || in1Len < M*4) return HEX_ERR_IN_TOO_SHORT;
    if(out0Len < M*4) return HEX_ERR_OUT_TOO_SHORT;
    helion_add((const float*)in0,(const float*)in1,(float*)out0,M);
    return HEX_OK;
}
"""

# --------------------------------------------------------------- uint8 kernels
# Unsigned modulo-256 add: unsigned wrap is defined behaviour, so the probe
# cannot be accused of relying on signed-overflow UB.
_U8_SLOW = """/* PATH_SLOW: scalar uint8 add, modulo 256. */
void helion_addu8(const unsigned char* in0, const unsigned char* in1,
                  unsigned char* out0, int n){
    for (int i = 0; i < n; ++i)
        out0[i] = (unsigned char)((unsigned)in0[i] + (unsigned)in1[i]);
}
"""

_U8_FAST_FAKE = """/* PATH_FAST_FAKE: 128-byte vector skeleton with a scalar body. */
void helion_addu8(const unsigned char* in0, const unsigned char* in1,
                  unsigned char* out0, int n){
    const int L = 128;
    const int nv = n / L, tail = n % L;
    for (int v = 0; v < nv; ++v)
        for (int j = 0; j < L; ++j){ int i = v*L + j;
            out0[i] = (unsigned char)((unsigned)in0[i] + (unsigned)in1[i]); }
    for (int j = 0; j < tail; ++j){ int i = nv*L + j;
        out0[i] = (unsigned char)((unsigned)in0[i] + (unsigned)in1[i]); }
}
"""

_U8_FAST = """/* PATH_FAST: real HVX byte add. Q6_Vb_vadd_VbVb wraps, matching the scalar
 * modulo-256 semantics exactly -- integer HVX has no rounding, so this must be
 * bit-exact, unlike the fp32 case. */
#include <hexagon_types.h>
#include <hexagon_protos.h>
void helion_addu8(const unsigned char* in0, const unsigned char* in1,
                  unsigned char* out0, int n){
    const int L = 128;
    const int nv = n / L, tail = n % L;
    for (int v = 0; v < nv; ++v){
        HVX_Vector va = *(const HVX_UVector*)(in0 + v*L);
        HVX_Vector vb = *(const HVX_UVector*)(in1 + v*L);
        *(HVX_UVector*)(out0 + v*L) = Q6_Vb_vadd_VbVb(va, vb);
    }
    for (int j = 0; j < tail; ++j){ int i = nv*L + j;
        out0[i] = (unsigned char)((unsigned)in0[i] + (unsigned)in1[i]); }
}
"""

_U8_BUGGY = """/* NEGATIVE CONTROL (fixture only): flips one output byte. */
#include <hexagon_types.h>
#include <hexagon_protos.h>
void helion_addu8(const unsigned char* in0, const unsigned char* in1,
                  unsigned char* out0, int n){
    const int L = 128;
    const int nv = n / L, tail = n % L;
    for (int v = 0; v < nv; ++v){
        HVX_Vector va = *(const HVX_UVector*)(in0 + v*L);
        HVX_Vector vb = *(const HVX_UVector*)(in1 + v*L);
        *(HVX_UVector*)(out0 + v*L) = Q6_Vb_vadd_VbVb(va, vb);
    }
    for (int j = 0; j < tail; ++j){ int i = nv*L + j;
        out0[i] = (unsigned char)((unsigned)in0[i] + (unsigned)in1[i]); }
    out0[n/2] ^= 0x01;   /* deliberate single-bit flip */
}
"""

U8_ADAPTER = """#include "helion_hexagon_abi.h"
void helion_addu8(const unsigned char*, const unsigned char*, unsigned char*, int);
int helion_kernel_entry(int mode,int M,int N,int K,float eps,
    const unsigned char* in0,int in0Len,const unsigned char* in1,int in1Len,
    const unsigned char* in2,int in2Len,unsigned char* out0,int out0Len){
    (void)mode;(void)N;(void)K;(void)eps;(void)in2;(void)in2Len;
    if(in0Len < M || in1Len < M) return HEX_ERR_IN_TOO_SHORT;
    if(out0Len < M) return HEX_ERR_OUT_TOO_SHORT;
    helion_addu8(in0,in1,out0,M);
    return HEX_OK;
}
"""

FP32_KERNELS = {
    "slow": _FP32_SLOW,
    "fast_fake": _FP32_FAST_FAKE,
    "fast": _FP32_FAST,
    "fast_buggy": _FP32_BUGGY,
}
U8_KERNELS = {
    "slow": _U8_SLOW,
    "fast_fake": _U8_FAST_FAKE,
    "fast": _U8_FAST,
    "fast_buggy": _U8_BUGGY,
}


@dataclass(frozen=True)
class JudgeReport:
    """Everything a comparison must state, pass or fail -- including WHICH
    policy was applied, so a non-bit-exact fp32 result can never later be
    mistaken for an implementation regression."""

    policy: str
    build_id: str
    run_id: str
    path_a: str
    path_b: str
    dtype: str
    numel: int
    wire_bytes: int
    mismatches: int
    max_ulp: int
    max_abs: float
    max_rel: float
    first_fail: int | None
    a_bits: str | None
    b_bits: str | None
    new_nonfinite: int
    rpc_rc_a: int
    rpc_rc_b: int

    @property
    def ok(self) -> bool:
        if self.rpc_rc_a != 0 or self.rpc_rc_b != 0:
            return False
        return self.first_fail is None

    def line(self) -> str:
        f = "-" if self.first_fail is None else str(self.first_fail)
        return (
            f"{self.path_a:>9}/{self.path_b:<10} {self.policy:<14} n={self.numel:<5} "
            f"mism={self.mismatches:<5} ulp={self.max_ulp:<4} "
            f"abs={self.max_abs:.2e} rel={self.max_rel:.2e} first={f:<5} "
            f"a={self.a_bits or '-':<9} b={self.b_bits or '-':<9} "
            f"nf={self.new_nonfinite} rc={self.rpc_rc_a}/{self.rpc_rc_b} "
            f"{'OK' if self.ok else 'FAIL'}"
        )


def _f32_ulp(x: float, y: float) -> int:
    ix = struct.unpack("<i", struct.pack("<f", x))[0]
    iy = struct.unpack("<i", struct.pack("<f", y))[0]
    return abs(ix - iy)


def compare(
    a: bytes,
    b: bytes,
    numel: int,
    dtype: str,
    policy: str,
    path_a: str,
    path_b: str,
    build_id: str,
    run_id: str,
    rc_a: int,
    rc_b: int,
) -> JudgeReport:
    """Compare two board outputs under an EXPLICIT policy."""
    esz = 4 if dtype == "fp32" else 1
    mism = sum(
        1
        for i in range(numel)
        if a[i * esz : (i + 1) * esz] != b[i * esz : (i + 1) * esz]
    )
    max_ulp = 0
    max_abs = 0.0
    max_rel = 0.0
    nonfinite = 0
    first_fail = None

    if dtype == "fp32":
        fa = struct.unpack(f"<{numel}f", a[: numel * 4])
        fb = struct.unpack(f"<{numel}f", b[: numel * 4])
        for i in range(numel):
            if math.isfinite(fa[i]) and not math.isfinite(fb[i]):
                nonfinite += 1
            u = _f32_ulp(fa[i], fb[i])
            d = abs(fa[i] - fb[i])
            r = d / abs(fa[i]) if fa[i] != 0 else (0.0 if d == 0 else math.inf)
            max_ulp = max(max_ulp, u)
            max_abs = max(max_abs, d)
            max_rel = max(max_rel, r)
            if policy == BIT_EXACT:
                bad = a[i * 4 : i * 4 + 4] != b[i * 4 : i * 4 + 4]
            else:  # FP32_V73_QF32 -- both conditions must hold
                bad = (
                    u > FP32_MAX_ULP
                    or d > FP32_ABS_TERM + FP32_REL_TERM * abs(fa[i])
                    or (math.isfinite(fa[i]) and not math.isfinite(fb[i]))
                )
            if bad and first_fail is None:
                first_fail = i
    else:
        for i in range(numel):
            if a[i] != b[i]:
                max_abs = max(max_abs, float(abs(a[i] - b[i])))
                if first_fail is None:
                    first_fail = i

    def bits(buf: bytes, i: int | None) -> str | None:
        return None if i is None else buf[i * esz : (i + 1) * esz].hex()

    return JudgeReport(
        policy=policy,
        build_id=build_id,
        run_id=run_id,
        path_a=path_a,
        path_b=path_b,
        dtype=dtype,
        numel=numel,
        wire_bytes=numel * esz,
        mismatches=mism,
        max_ulp=max_ulp,
        max_abs=max_abs,
        max_rel=max_rel,
        first_fail=first_fail,
        a_bits=bits(a, first_fail),
        b_bits=bits(b, first_fail),
        new_nonfinite=nonfinite,
        rpc_rc_a=rc_a,
        rpc_rc_b=rc_b,
    )


def fp32_corpus(numel: int) -> tuple[list[float], list[float]]:
    """Deterministic fp32 inputs spanning the declared scope.

    Covers signs, near-cancellation, several exponent decades from about 2^-20
    to 2^20, and results that land close to zero while staying normal. NaN, Inf
    and subnormals are OUT of scope this round.
    """
    a: list[float] = []
    b: list[float] = []
    for i in range(numel):
        k = i % 8
        e = float(2 ** (((i // 8) % 21) - 10))  # 2^-10 .. 2^10 per operand
        if k == 0:  # plain positive
            x, y = 1.25 * e, 2.5 * e
        elif k == 1:  # plain negative
            x, y = -3.75 * e, -0.5 * e
        elif k == 2:  # mixed sign
            x, y = 7.5 * e, -1.25 * e
        elif k == 3:  # near cancellation (result close to 0, still normal)
            x, y = 1.0000001 * e, -1.0 * e
        elif k == 4:  # wide exponent gap: small vanishes into large
            x, y = 1048576.0 * e, 9.5367431640625e-07 * e
        elif k == 5:  # equal magnitudes, exact doubling
            x, y = 3.0 * e, 3.0 * e
        elif k == 6:  # odd mantissas, rounding-sensitive
            x, y = 1.3333333 * e, 2.6666667 * e
        else:  # exact cancellation to signed zero
            x, y = 5.5 * e, -5.5 * e
        a.append(x)
        b.append(y)
    return a, b


def u8_corpus(n: int) -> tuple[bytes, bytes]:
    """Deterministic uint8 inputs that exercise modulo-256 wraparound."""
    a = bytes((i * 7 + 3) % 256 for i in range(n))
    b = bytes((i * 199 + 251) % 256 for i in range(n))
    return a, b


def vector_split(numel: int, lanes: int) -> tuple[int, int]:
    """(full HVX vector iterations, scalar tail elements)."""
    return numel // lanes, numel % lanes


def hvx_evidence(so_path: Path, sdk_root: Path, symbol: str) -> dict[str, object]:
    """Disassemble the built skel and prove real HVX instructions are present.

    Identical results are NOT proof that PATH_FAST was taken -- a fast path that
    silently degenerated to scalar would also match. Only the instruction stream
    settles it.
    """
    import subprocess

    objdump = next(
        (sdk_root / "tools" / "HEXAGON_Tools").glob("*/Tools/bin/hexagon-llvm-objdump"),
        None,
    )
    if objdump is None:
        raise FileNotFoundError("hexagon-llvm-objdump not found in the SDK")
    text = subprocess.run(
        [str(objdump), "-d", str(so_path)], capture_output=True, text=True, check=True
    ).stdout
    marker = f"<{symbol}>:"
    if marker not in text:
        raise AssertionError(f"{symbol} not found in the disassembly")
    body = text.split(marker, 1)[1].split("\n\n", 1)[0]
    # NOTE: the mnemonic is `vmemu` (unaligned vector memory), not `vmem` -- a
    # grep for "vmem(" reports zero on a body full of vector traffic. A LOAD
    # reads `vN = vmemu(...)`, a STORE writes `vmemu(...) = vN`; which side of
    # the `=` the vmemu sits on is what distinguishes them.
    lines = body.splitlines()
    return {
        "vector_loads": sum(1 for ln in lines if "= vmemu(" in ln),
        "vector_stores": sum(
            1
            for ln in lines
            if "vmemu(" in ln and "=" in ln and ln.index("vmemu(") < ln.index("=")
        ),
        "vector_adds": sum(1 for ln in lines if "vadd(" in ln and ".sf" in ln)
        + sum(1 for ln in lines if "vadd(" in ln and ".b" in ln),
        "qf32_converts": sum(1 for ln in lines if ".sf = v" in ln and ".qf32" in ln),
        "scalar_adds": sum(1 for ln in lines if "sfadd(" in ln)
        + sum(1 for ln in lines if "memb(" in ln and "add(" in ln),
        "hardware_loops": body.count("endloop0"),
    }


def new_run_id() -> str:
    return "r" + uuid.uuid4().hex[:12]
