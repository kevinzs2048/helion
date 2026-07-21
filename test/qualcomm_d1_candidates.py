"""D1 candidate epilogues. DIAGNOSTIC BUILDS ONLY -- no public mode is issued.

Three candidates for the Q4 fidelity problem, plus two attribution variants that
exist only to split the error between the individual roundings:

===  ==========================================================================
A    the shipped algorithm (mode 17 / mode 15): every qf32 result is narrowed
     back to IEEE sf immediately, so the D loop carries an sf accumulator.
B    product AND accumulator stay in qf32 for the whole D loop; the only
     narrowing is the single one at the exit.
C    HVX integer dot with the SCALAR IEEE epilogue -- bit-exact against the host
     by construction, and required to prove it on silicon rather than inherit it.
A1   narrow after the multiply, accumulate in qf32   (isolates the add's narrow)
A2   keep the product in qf32, narrow after the add  (isolates the mul's narrow)
===  ==========================================================================

The candidates are compiled under the EXISTING epilogue mode numbers so that no
production mode number is consumed by an implementation that may lose. The build
id differs, so the build cache and the numerics identity stay distinct; a mode
number is not what tells these apart.

## The one fact that made this project possible to attempt

``Q6_Vsf_vadd_VsfVsf`` / ``Q6_Vsf_vmpy_VsfVsf`` -- true IEEE vector fp32 -- are
declared in the SDK header but are **rejected by the compiler at -mv73**
("Cannot select: intrinsic llvm.hexagon.V6.vadd.sf.sf.128B") and accepted at
-mv79. They are not available on this board, so "make HVX IEEE" is not on the
table. ``Q6_Vqf32_vadd_Vqf32Vqf32``, ``Q6_Vqf32_vadd_Vqf32Vsf`` and
``Q6_Vqf32_vmpy_Vqf32Vqf32`` do compile at -mv73, which is what makes B
possible. ``Q6_Vqf32_equals_Vsf`` does NOT -- the header gates it behind
``__HVX_ARCH__ >= 81`` -- so lifting an sf value into qf32 is done by an exact
multiply by 1.0f instead.
:func:`toolchain_probe` re-establishes both facts rather than trusting this note.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from helion._compiler.qualcomm import f32_epilogue as ep

# The candidates ride on the existing epilogue modes. No new mode is allocated
# in D1; the ruling is that only the winner gets one, in D2.
MODE_FOR_CANDIDATE = {
    "A": ep.MODE_Q4_PARTIAL_EPILOGUE_F32_HVX_V1,
    "B": ep.MODE_Q4_PARTIAL_EPILOGUE_F32_HVX_V1,
    "A1": ep.MODE_Q4_PARTIAL_EPILOGUE_F32_HVX_V1,
    "A2": ep.MODE_Q4_PARTIAL_EPILOGUE_F32_HVX_V1,
    "C": ep.MODE_Q4_PARTIAL_EPILOGUE_F32_V1,
}
CANDIDATES = ("A", "B", "A1", "A2", "C")

# The accumulate/narrow shape of each candidate, asserted against the
# disassembly rather than described. `loop_narrows` is how many qf32->sf
# conversions the D loop is allowed to contain, per 32-lane group.
CANDIDATE_SHAPE = {
    "A": {"loop_narrows": 2, "why": "narrow after the multiply and after the add"},
    "A1": {"loop_narrows": 1, "why": "narrow after the multiply only"},
    "A2": {"loop_narrows": 1, "why": "narrow after the add only"},
    "B": {"loop_narrows": 0, "why": "nothing narrows until the exit"},
    "C": {"loop_narrows": 0, "why": "scalar IEEE; no qf32 at all"},
}


def _hvx_kernel(candidate: str, perf: bool = False) -> str:
    """The HVX epilogue body for one candidate.

    Everything outside the D loop -- scale validation, the column safety mask,
    the subnormal/non-finite fallback to the scalar statements -- is IDENTICAL
    across candidates and identical to the shipped kernel. Only the accumulation
    differs, so a difference in the numbers cannot come from anywhere else.
    """
    if candidate == "A":
        loop = """
                HVX_Vector term = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vp, vw));
                acc = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(acc, term));"""
        init = "HVX_Vector acc = Q6_V_vzero();"
        exit_ = """
            HVX_Vector accs = acc;
            HVX_Vector vo = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(acc, va));"""
    elif candidate == "A1":
        # narrow after the multiply, accumulate in qf32
        loop = """
                HVX_Vector term = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vp, vw));
                acc = d ? Q6_Vqf32_vadd_Vqf32Vsf(acc, term)
                        : Q6_Vqf32_vmpy_VsfVsf(term, vone);"""
        init = "HVX_Vector acc = Q6_V_vzero();"
        exit_ = """
            HVX_Vector accs = Q6_Vsf_equals_Vqf32(acc);
            HVX_Vector vo = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vmpy_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(va, vone)));"""
    elif candidate == "A2":
        # product stays qf32, narrow after the add
        loop = """
                HVX_Vector term = Q6_Vqf32_vmpy_VsfVsf(vp, vw);
                acc = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(term, acc));"""
        init = "HVX_Vector acc = Q6_V_vzero();"
        exit_ = """
            HVX_Vector accs = acc;
            HVX_Vector vo = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(acc, va));"""
    elif candidate == "B":
        # product and accumulator both qf32; ONE narrow, at the exit
        loop = """
                HVX_Vector term = Q6_Vqf32_vmpy_VsfVsf(vp, vw);
                acc = d ? Q6_Vqf32_vadd_Vqf32Vqf32(acc, term) : term;"""
        init = "HVX_Vector acc = Q6_V_vzero();"
        exit_ = """
            HVX_Vector accs = Q6_Vsf_equals_Vqf32(acc);
            HVX_Vector vo = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vmpy_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(va, vone)));"""
    else:
        raise KeyError(candidate)

    snapshot = ("" if perf else "*(HVX_UVector*)accbuf = accs;")
    accchk = ("" if perf else
              "if (hepi_is_tiny_nonzero(accbuf[j])) { reason = 5; } else")
    accdecl = ("" if perf else "float accbuf[32];")
    return f"""
#include <hexagon_types.h>
#include <hexagon_protos.h>
/* D1 candidate {candidate}: {CANDIDATE_SHAPE[candidate]['why']}.
 * DIAGNOSTIC BUILD -- not a registered mode. */

static int hepi_normal_or_zero(float f) {{
    unsigned int u;
    memcpy(&u, &f, 4);
    if (u & 0x80000000u) return 0;
    if ((u & 0x7F800000u) == 0x7F800000u) return 0;
    if ((u & 0x7F800000u) == 0u && (u & 0x007FFFFFu)) return 0;
    return 1;
}}

static int hepi_is_tiny_nonzero(float f) {{
    unsigned int u;
    memcpy(&u, &f, 4);
    u &= 0x7FFFFFFFu;
    return u != 0u && u < 0x00800000u;
}}

#define HEPI_MAX_N 8192
static unsigned char colsafe[HEPI_MAX_N];

int f32_epilogue_hvx(const int* partial, const float* wscale, const float* ascale,
                     float* out, int M, int D, int N, int* counters) {{
    if (N > HEPI_MAX_N) return f32_epilogue_scalar(partial, wscale, ascale,
                                                   out, M, D, N);
    for (int i = 0; i < D * N; ++i) {{
        int rc = hepi_scale_ok(wscale[i]);
        if (rc != HEX_OK) return rc;
    }}
    for (int m = 0; m < M; ++m) {{
        int rc = hepi_scale_ok(ascale[m]);
        if (rc != HEX_OK) return rc;
    }}
    if (counters) for (int i = 0; i < 6; ++i) counters[i] = 0;

    for (int n = 0; n < N; ++n) {{
        int safe = 1;
        for (int d = 0; d < D; ++d) {{
            if (!hepi_normal_or_zero(wscale[d * N + n])) {{ safe = 0; break; }}
        }}
        colsafe[n] = (unsigned char)safe;
    }}

    {accdecl}
    for (int m = 0; m < M; ++m) {{
        HVX_Vector va = Q6_V_vsplat_R(*(const int*)(const void*)&ascale[m]);
        /* Lifting an sf value into qf32 needs Q6_Vqf32_equals_Vsf, which the
         * header gates behind __HVX_ARCH__ >= 81 and this board does not have.
         * Multiplying by exactly 1.0f is the v73 way to the same value: the
         * product is exact, and the result is already in qf32. */
        const float one_f = 1.0f;
        HVX_Vector vone = Q6_V_vsplat_R(*(const int*)(const void*)&one_f);
        for (int n0 = 0; n0 + 32 <= N; n0 += 32) {{
            {init}
            for (int d = 0; d < D; ++d) {{           /* strictly ascending */
                HVX_Vector vp = Q6_Vsf_equals_Vw(
                    *(const HVX_UVector*)(partial + (long)(m * D + d) * N + n0));
                HVX_Vector vw = *(const HVX_UVector*)(wscale + (long)d * N + n0);{loop}
            }}{exit_}
            {snapshot}
            *(HVX_UVector*)(out + m * N + n0) = vo;

            for (int j = 0; j < 32; ++j) {{
                const int n = n0 + j;
                int reason = 0;
                if (!hepi_normal_or_zero(ascale[m])) reason = 4;
                else if (!colsafe[n]) reason = 3;
                if (!reason) {{
                    {accchk}
                    if (!hepi_finite(out[m * N + n])) reason = 6;
                    else if (hepi_is_tiny_nonzero(out[m * N + n])) reason = 5;
                }}
                if (counters) counters[0]++;
                if (reason) {{
                    float acc_s = 0.0f;
                    for (int d = 0; d < D; ++d) {{
                        float p = (float)partial[(m * D + d) * N + n];
                        float term = p * wscale[d * N + n];
                        acc_s = acc_s + term;
                    }}
                    float o = acc_s * ascale[m];
                    if (!hepi_finite(o)) return HEX_KSTAT_NUMERIC_OVERFLOW;
                    out[m * N + n] = o;
                    if (counters) {{
                        if (reason == 3) counters[2]++;
                        else if (reason == 4) counters[3]++;
                        else if (reason == 5) counters[4]++;
                        else counters[5]++;
                    }}
                }} else {{
                    if (!hepi_finite(out[m * N + n]))
                        return HEX_KSTAT_NUMERIC_OVERFLOW;
                    if (counters) counters[1]++;
                }}
            }}
        }}
    }}
    return HEX_OK;
}}
"""


def kernel_c(candidate: str, perf: bool = False) -> str:
    """Full translation unit for one candidate.

    ``perf=True`` drops the diagnostic accumulator snapshot and the subnormal
    check that reads it. That is a DIFFERENT KERNEL from the one the numbers in
    steps 2 and 3 came from, and it is used only for timing.
    """
    if candidate == "C":
        return ep.kernel_c()               # the shipped scalar epilogue, verbatim
    scalar_part = ep.BLOB_CHECK_C + '#include "helion_f32_epilogue.h"\n'
    scalar_part += ep.KERNEL_SCALAR_C
    return scalar_part + _hvx_kernel(candidate, perf=perf)


def sources(candidate: str, perf: bool = False) -> tuple[str, str]:
    return (kernel_c(candidate, perf=perf),
            ep.adapter_c(MODE_FOR_CANDIDATE[candidate]))


# ------------------------------------------------------------------ probes ---

def _tools_bin(sdk_root: Path) -> Path:
    cands = sorted((Path(sdk_root) / "tools" / "HEXAGON_Tools").glob("*/Tools/bin"))
    if not cands:
        raise FileNotFoundError(f"no HEXAGON_Tools under {sdk_root}")
    return cands[-1]


def toolchain_probe(sdk_root: Path) -> dict:
    """Which vector float intrinsics this toolchain accepts AT -mv73.

    Re-measured rather than remembered: the whole shape of this project depends
    on IEEE vector fp32 being unavailable here, and that is a property of the
    toolchain, not of a comment.
    """
    cc = _tools_bin(sdk_root) / "hexagon-clang"
    probes = {
        "qf32_native_accumulate": (
            "HVX_Vector f(HVX_Vector a, HVX_Vector b){"
            " return Q6_Vqf32_vadd_Vqf32Vqf32(a,b); }"),
        "qf32_mpy_qf32qf32": (
            "HVX_Vector f(HVX_Vector a, HVX_Vector b){"
            " return Q6_Vqf32_vmpy_Vqf32Vqf32(a,b); }"),
        "qf32_from_sf_v81_intrinsic": (
            "HVX_Vector f(HVX_Vector a){ return Q6_Vqf32_equals_Vsf(a); }"),
        "qf32_mixed_add": (
            "HVX_Vector f(HVX_Vector a, HVX_Vector b){"
            " return Q6_Vqf32_vadd_Vqf32Vsf(a,b); }"),
        "ieee_vector_add": (
            "HVX_Vector f(HVX_Vector a, HVX_Vector b){"
            " return Q6_Vsf_vadd_VsfVsf(a,b); }"),
        "ieee_vector_mpy": (
            "HVX_Vector f(HVX_Vector a, HVX_Vector b){"
            " return Q6_Vsf_vmpy_VsfVsf(a,b); }"),
    }
    out = {}
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        for name, body in probes.items():
            src = Path(td) / f"{name}.c"
            src.write_text("#include <hexagon_types.h>\n"
                           "#include <hexagon_protos.h>\n" + body + "\n")
            rc = subprocess.run(
                [str(cc), "-mv73", "-mhvx", "-mhvx-length=128B", "-O2",
                 "-ffp-contract=off", "-c", str(src), "-o", str(src) + ".o"],
                capture_output=True, text=True)
            out[name] = {"compiles_at_mv73": rc.returncode == 0,
                         "error": (rc.stderr.strip().splitlines() or [""])[0][:120]
                         if rc.returncode else ""}
    return out


def qf32_shape_evidence(so_path: Path, sdk_root: Path,
                        symbol: str = "f32_epilogue_hvx") -> dict:
    """Count the qf32 ops and the narrowings in the built object.

    ``vconv_sf_qf32`` is the qf32 -> IEEE narrowing. Candidate B's whole claim is
    that the D loop contains none of them, and that claim is checked here against
    the instructions that were actually emitted.
    """
    import qualcomm_m5b_judge as m5b_judge

    import re

    body = m5b_judge.entry_disassembly(so_path, sdk_root, symbol).lower()
    def n(pat):
        return len(re.findall(pat, body))
    return {
        "symbol": symbol,
        # v73 spells these `vD.qf32 = vadd(vA.sf, vB.sf)` etc.; the OPERAND type
        # is what says whether the accumulator round-tripped through IEEE sf.
        "mpy_sf_sf": n(r"\.qf32\s*=\s*vmpy\(v\d+\.sf,v\d+\.sf\)"),
        "mpy_qf32_qf32": n(r"\.qf32\s*=\s*vmpy\(v\d+\.qf32,v\d+\.qf32\)"),
        "add_sf_sf": n(r"\.qf32\s*=\s*vadd\(v\d+\.sf,v\d+\.sf\)"),
        "add_qf32_qf32": n(r"\.qf32\s*=\s*vadd\(v\d+\.qf32,v\d+\.qf32\)"),
        "add_qf32_sf": n(r"\.qf32\s*=\s*vadd\(v\d+\.qf32,v\d+\.sf\)"
                         r"|\.qf32\s*=\s*vadd\(v\d+\.sf,v\d+\.qf32\)"),
        # the narrowing: `vX.sf = vY.qf32`
        "narrow_qf32_to_sf": n(r"\.sf\s*=\s*v\d+\.qf32"),
        "qf32_total": body.count("qf32"),
        "sfadd": body.count("sfadd"),
        "sfmpy": body.count("sfmpy"),
        "vrmpy": body.count("vrmpy"),
        "instructions": sum(1 for ln in body.splitlines() if ln.strip()),
    }


# What each candidate's disassembly MUST look like. The narrow budget is the
# whole claim for B, so it is asserted against emitted instructions.
NARROW_BUDGET = {
    "A": (8, 12),        # one after every qf32 op in the unrolled loop
    "A1": (4, 12),
    "A2": (4, 12),
    "B": (0, 3),         # exit narrow + the accbuf safety snapshot, nothing more
    "C": (0, 0),         # scalar IEEE: no qf32 anywhere
}


def assert_candidate_shape(candidate: str, ev: dict) -> list[str]:
    """Refuse a candidate whose emitted code is not the algorithm it claims."""
    bad = []
    lo, hi = NARROW_BUDGET[candidate]
    if not (lo <= ev["narrow_qf32_to_sf"] <= hi):
        bad.append(f"{candidate}: {ev['narrow_qf32_to_sf']} qf32->sf narrowings, "
                   f"expected {lo}..{hi}")
    if candidate == "B":
        if not ev["add_qf32_qf32"]:
            bad.append("B: no native qf32+qf32 add -- the accumulator is not qf32")
        if ev["add_sf_sf"]:
            bad.append("B: an sf+sf add is present -- the accumulator round-trips")
        if not ev["mpy_qf32_qf32"]:
            bad.append("B: the exit scale is not a qf32*qf32 multiply")
    if candidate == "A":
        if not ev["add_sf_sf"] or ev["add_qf32_qf32"]:
            bad.append("A: this is not the shipped sf-accumulator algorithm")
    if candidate == "C":
        if ev["qf32_total"]:
            bad.append("C: qf32 present -- that is not the scalar IEEE epilogue")
        if not ev["sfadd"] or not ev["sfmpy"]:
            bad.append("C: no scalar IEEE add/multiply")
    return bad
