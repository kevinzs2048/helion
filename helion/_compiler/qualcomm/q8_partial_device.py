"""Device-JIT plumbing for the int8 integer-partial out-gate (mode 256).

This is the structured half of the compiler-device bridge for the partial ABI.
The fp32-add path in ``device_jit`` stays exactly as it was; this module adds the
``q8_partial_i32`` ABI as an explicit ``BufferSpec``/``LaunchSpec`` -- every
dtype, byte length, and physical layout is stated, and the runtime shape (M/N/K)
is marked runtime so it can never masquerade as a compile-time specialization in
the build key.

The compute kernel arrives from the compiler's matmul-region lowering
(``c_ast_walker._emit_q8_partial_region_c``); this module wraps it with:

* the shared ``hpk_check`` validator (one implementation, from ``pack_format``),
* a mode-256 marshalling adapter that validates the FULL HPK1 blob, extracts the
  packed body pointer, and calls the compute kernel -- and contains no dot,
  accumulate, matmul or vrmpy arithmetic of its own.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from dataclasses import dataclass

from . import pack_format as pf

# The partial rides the same device mode as the JIT single-kernel add: 256. (The
# quantized-dispatch ``q8_partial`` module's mode 10 is a different transport and
# is deliberately not reused here.)
MODE_Q8_PARTIAL_DEVICE = 256
K_BLOCK = pf.K_BLOCK          # 256
N_TILE = pf.N_TILE            # 64
LAYOUT_ID = pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1     # 1
LAYOUT_VERSION = 1


@dataclass(frozen=True)
class BufferSpec:
    """One marshalled buffer. Everything the adapter needs to check it, stated.

    ``length_expr`` is a formula over the runtime shape (M, N, K, D) -- it is the
    CONTRACT the adapter enforces, not a baked number, so one artifact serves
    every accepted shape.
    """

    name: str              # in0 / in1 / in2 / out0
    role: str              # activation / weight_blob / empty / partial_out
    dtype: str             # uint8 / hpk1_blob / none / int32
    elem_bytes: int        # 1 / 1 / 0 / 4
    length_expr: str       # "M*K" / "hpk1_total" / "0" / "M*D*N*4"
    physical_layout: str   # "row_major[M,K]" / layout name / "" / "row_major[M,D,N]"


@dataclass(frozen=True)
class Q8PartialLaunchSpec:
    """The int8-partial ABI as a structured spec. Compile-invariant fields key
    the build; the exact shape is recorded but marked runtime."""

    source_language: str            # "c++"
    lowering_path: str              # slow | fast
    symbol: str                     # the region-lowered compute entry
    mode: int                       # 256
    layout_id: int                  # 1
    layout_version: int             # 1
    k_block: int                    # 256
    n_tile: int                     # 64
    shape_binding: str              # "runtime" -- M/N/K are NOT compile-specialized
    grid_rank: int                  # 1
    buffers: tuple[BufferSpec, ...]
    # exact invocation shape: recorded for the adapter's length checks and the
    # manifest, DELIBERATELY excluded from the build key (see build_canonical).
    m: int
    n: int
    k: int
    d: int

    def build_canonical(self) -> str:
        """Canonical form for the BUILD key: compile-invariant fields only.

        M/N/K/D are omitted on purpose -- the compute source does not bake them,
        so two shapes that share source/adapter/spec-shape share a build. Baking
        a runtime shape here would be exactly the "runtime shape masquerading as a
        specialization" the contract forbids.
        """
        d = {
            "source_language": self.source_language,
            "lowering_path": self.lowering_path,
            "symbol": self.symbol,
            "mode": self.mode,
            "layout_id": self.layout_id,
            "layout_version": self.layout_version,
            "k_block": self.k_block,
            "n_tile": self.n_tile,
            "shape_binding": self.shape_binding,
            "grid_rank": self.grid_rank,
            "buffers": [asdict(b) for b in self.buffers],
        }
        return json.dumps(d, sort_keys=True)

    def build_sha256(self) -> str:
        return hashlib.sha256(self.build_canonical().encode()).hexdigest()

    def full_canonical(self) -> str:
        """Everything including the exact shape -- for the manifest, not the key."""
        d = json.loads(self.build_canonical())
        d.update({"M": self.m, "N": self.n, "K": self.k, "D": self.d})
        return json.dumps(d, sort_keys=True)


def q8_partial_spec(symbol: str, m: int, n: int, k: int,
                    lowering_path: str = "slow") -> Q8PartialLaunchSpec:
    """Build the structured spec for one invocation, validating the ABI shape.

    Fail-loud (no tail, no fallback) on a shape the layout does not admit -- the
    same rule ``pack_format`` and the emitter enforce, restated at the bridge so
    an illegal shape is refused here rather than producing wrong bytes.
    """
    if m <= 0 or n <= 0 or k <= 0:
        raise ValueError(f"M/N/K must be positive, got M={m} N={n} K={k}")
    if k % K_BLOCK != 0:
        raise ValueError(f"K={k} not a multiple of {K_BLOCK}")
    if n % N_TILE != 0:
        raise ValueError(f"N={n} not a multiple of {N_TILE}")
    d = k // K_BLOCK
    buffers = (
        BufferSpec("in0", "activation", "uint8", 1, "M*K", "row_major[M,K]"),
        BufferSpec("in1", "weight_blob", "hpk1_blob", 1, "hpk1_total",
                   "HELION_Q8X4X2_KBLOCK_V1"),
        BufferSpec("in2", "empty", "none", 0, "0", ""),
        BufferSpec("out0", "partial_out", "int32", 4, "M*D*N*4",
                   "row_major[M,D,N]"),
    )
    return Q8PartialLaunchSpec(
        source_language="c++", lowering_path=lowering_path, symbol=symbol,
        mode=MODE_Q8_PARTIAL_DEVICE, layout_id=LAYOUT_ID,
        layout_version=LAYOUT_VERSION, k_block=K_BLOCK, n_tile=N_TILE,
        shape_binding="runtime", grid_rank=1, buffers=buffers,
        m=m, n=n, k=k, d=d)


def kernel_cpp(compute_source: str) -> str:
    """The kernel translation unit: the shared blob validator + the region-
    lowered compute kernel. ``hpk_check`` is DEFINED here (one implementation)
    and only DECLARED to the adapter.

    The compute source is wrapped in ``extern "C"`` for the DEVICE build so its
    symbol is unmangled (the adapter binds it by plain name, and the disassembly
    finds it). Any ``#include`` the compute source carries -- the FAST/HVX body
    leads with ``<hexagon_types.h>`` etc. -- is HOISTED ABOVE the ``extern "C"``
    block: pulling a C++ header into ``extern "C"`` scope is a defect. The SLOW
    body has no includes, so its output is unchanged (byte-identical) and its
    build id does not move.
    """
    includes, body = _split_includes(compute_source)
    return (pf.BLOB_CHECK_C
            + '#include "helion_q8_partial.h"\n'
            + includes
            + 'extern "C" {\n' + body + '\n}\n')


def _split_includes(source: str) -> tuple[str, str]:
    """Separate ``#include`` lines (hoisted, in order) from the rest of the
    compute source. Line-oriented so an ``#include`` inside a string/comment (of
    which the generated kernels have none) is not a concern here."""
    inc, rest = [], []
    for line in source.splitlines(keepends=True):
        (inc if line.lstrip().startswith("#include") else rest).append(line)
    return "".join(inc), "".join(rest)


def adapter_cpp(spec: Q8PartialLaunchSpec) -> str:
    """The mode-256 marshalling adapter. Validate + cast + call, no arithmetic.

    Reuses the single ``hpk_check`` (declared in helion_pack_format.h); extracts
    the packed-body pointer from the FULL blob; enforces exact buffer lengths.
    Contains no dot/accumulate/matmul/vrmpy -- a test parses it to prove that.
    """
    return f"""/* GENERATED device-JIT adapter for {spec.symbol} -- marshalling only.
 *
 * int8 integer partial out-gate, mode {spec.mode}. in1 is the FULL HPK1 blob;
 * this validates it with the shared hpk_check, takes the packed-body pointer at
 * mp.packed_off, and calls the compute kernel. No arithmetic lives here.
 */
#include "helion_hexagon_abi.h"
#include "helion_pack_format.h"
#include "helion_q8_partial.h"

/* Region-lowered compute kernel, external so this build binds to exactly it. */
extern "C" int {spec.symbol}(const unsigned char*, const signed char*, int*,
                             int, int, int);

extern "C" int helion_kernel_entry(int mode, int M, int N, int K, float eps,
    const unsigned char* in0, int in0Len, const unsigned char* in1, int in1Len,
    const unsigned char* in2, int in2Len, unsigned char* out0, int out0Len) {{
    (void)eps; (void)in2;
    if (mode != {spec.mode}) return HEX_ERR_BAD_MODE;
    if (M <= 0) return HEX_KSTAT_BAD_M;
    /* in2 is strictly empty in this ABI. */
    if (in2Len != 0) return HEX_KSTAT_IN2_NOT_EMPTY;
    {{
        hpk_map mp;
        int rc = hpk_check(in1, in1Len, K, N,
                           HPK_LAYOUT_HELION_Q8X4X2_KBLOCK_V1, &mp);
        if (rc != HEX_OK) return rc;
        /* EXACT lengths: a differently-shaped activation or output buffer is a
         * different idea of the shape and must surface here, not as wrong bytes. */
        if (in0Len != M * K) return HEX_KSTAT_ACT_LEN;
        if (out0Len != M * mp.d * N * 4) return HEX_KSTAT_OUT_LEN;
        if (!in0 || !in1 || !out0) return HEX_ERR_NULL_USED_BUF;
        return {spec.symbol}(in0, (const signed char*)(in1 + mp.packed_off),
                             (int*)(void*)out0, M, K, N);
    }}
}}
"""


def body_offset_length(k: int, n: int) -> tuple[int, int]:
    """(packed_off, packed_bytes) of the q8x4x2 body inside a HELION blob, so a
    caller can slice the body out of the full blob to hash it separately."""
    geo = pf.blob_geometry(LAYOUT_ID, k, n)
    return geo.packed_off, geo.packed_bytes
