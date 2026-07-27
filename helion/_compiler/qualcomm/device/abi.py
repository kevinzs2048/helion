"""Helion Hexagon wire ABI (v2) -- single source of truth for host AND skel.

The IDL (``helion_hexagon.idl``) fixes the transport signature; this module
fixes everything the signature does not express: the version handshake, the
buffer-arity contract, the dtype/length rules, and the deployment-layer error
codes. Both sides read their constants from here (the skel wrapper is generated
with these values baked in), so a host/skel skew is a build error rather than a
runtime mystery.

Wire unit is BYTES for every dtype. The prototype's "pass bytes, divide by 4"
pseudo-byte convention is deliberately not carried over -- it only works for
4-byte dtypes and has repeatedly produced silent zero-length outputs.
"""

from __future__ import annotations

from dataclasses import dataclass

# --- version handshake -------------------------------------------------------
# Bump ONLY when the wire signature or these contracts change; qaic reruns then,
# and the skel wrapper is regenerated. A host/skel mismatch fails before any
# kernel work runs (the skel wrapper checks this first).
ABI_VERSION = 2

# --- buffer arity ------------------------------------------------------------
# Fixed 3-in / 1-out (tech-lead decision):
#   add     -> in0, in1        RMSNorm -> in0 (x),  in1 (weight)
#   matmul  -> in0 (act), in1 (packed weight)
#   in2     -> bias / residual / future metadata headroom
# An UNUSED input carries logical length 0. The transport may still receive an
# aligned dummy pointer (some FastRPC builds reject NULL), but the LOGICAL byte
# count stays 0 and the kernel must not read it.
ABI_NUM_INPUTS = 3
ABI_NUM_OUTPUTS = 1

# --- return-code bands -------------------------------------------------------
# The rc a skel returns is partitioned, and the partition is part of the ABI:
#
#   0            success
#   1 .. 999     KERNEL status -- the kernel ran and reports its own outcome
#                (e.g. 201 = VTCM acquire failed). Defined per kernel.
#   1000 .. 1999 ABI / marshaling error -- the CALL was malformed and the kernel
#                never ran (version skew, buffer too short, bad mode).
#   transport / domain failures never appear here at all: they surface as host
#   exceptions, because a dead transport has no rc to report.
#
# Keeping these apart is what lets a caller answer "did my kernel run?" without
# guessing. Calling a 1004 a "kernel error" is a category mistake: nothing of
# the kernel executed -- the marshaling layer rejected the call.
KERNEL_STATUS_MIN = 1
KERNEL_STATUS_MAX = 999
ABI_ERROR_MIN = 1000
ABI_ERROR_MAX = 1999

# --- deployment-layer error codes (skel -> host) -----------------------------
# POSITIVE, and >= 1000 by convention. v1 used negative codes and they did not
# survive the wire: FastRPC remaps a negative method return value (measured on
# v73: -1 -> 78, -1001 -> 512), so every distinct ABI error arrived as the same
# opaque 512 and the host could not tell them apart. Small positive values pass
# through unchanged (measured: 7 -> 7), so the codes are positive now. A kernel's
# own status must therefore stay below 1000.
HEX_OK = 0
HEX_ERR_ABI_VERSION = 1001  # host/skel ABI skew
HEX_ERR_OUT_TOO_SHORT = 1002  # out0Len < what the kernel writes
HEX_ERR_BAD_MODE = 1003  # unknown mode selector
HEX_ERR_IN_TOO_SHORT = 1004  # an input shorter than the declared shape needs
HEX_ERR_NULL_USED_BUF = 1005  # a buffer with logical len > 0 arrived NULL
HEX_ERR_LEGACY_UNSUPPORTED = 1006  # legacy pointer path invoked in a resident-only skel

# --- resident FD+offset entrypoint (F-A2.2) ---------------------------------
# A SECOND entrypoint (helion_hexagon_run_resident) carries operands as rpcmem
# FDs + a packed descriptor, mapped on the DSP via HAP_mmap and addressed
# strictly as dsp_base + byte_offset. Versioned independently of the wire ABI:
# a runner/skel that speaks the pointer ABI but not this one is a distinct skew.
#
# v3 (F-A3): the entrypoint now genuinely consumes in0/in1/in2 (activation,
# packed weight blob, qparam / bias) plus the M/N/K projection extents, so the
# real Q8 projection (mode 513) and fp32 bias-add (mode 514) run resident. The
# scalar F-A1 kernels (mode 1/2) run under the same v3 contract with in1/in2
# carrying logical length 0, so a single entrypoint version covers both.
RESIDENT_ENTRY_ABI_VERSION = 3

# Packed operand descriptor, little-endian, C-struct compatible. The ARM runner
# writes it; the DSP resolver reads it. Fixed layout so neither side guesses.
#   int64  fd
#   int64  mapping_generation
#   int64  storage_bytes
#   int64  byte_offset
#   int64  logical_bytes
#   int32  dtype_code
#   int32  rank
#   int64  shape[4]
#   int64  strides[4]
RESIDENT_OPERAND_DESC_BYTES = 5 * 8 + 2 * 4 + 8 * 8  # 112
RESIDENT_MAX_RANK = 4

# dtype -> stable wire code (never reorder; the DSP switch depends on it).
RESIDENT_DTYPE_CODES = {
    "fp32": 0,
    "fp16": 1,
    "int32": 2,
    "int8": 3,
    "uint8": 4,
    "int4": 5,
}

# dtype_code -> element size in bytes, for the DSP-side layout validator. int4 is
# sub-byte (two nibbles per byte) and is NOT part of the F-A2.3 PoC scope, so it
# has no whole-byte itemsize here; a descriptor carrying it is rejected as an
# unsupported dtype rather than silently mis-sized. Keyed by CODE (not name) so
# the C mirror can index it by the dtype_code it just read off the descriptor.
RESIDENT_DTYPE_ITEMSIZE = {
    RESIDENT_DTYPE_CODES["fp32"]: 4,
    RESIDENT_DTYPE_CODES["fp16"]: 2,
    RESIDENT_DTYPE_CODES["int32"]: 4,
    RESIDENT_DTYPE_CODES["int8"]: 1,
    RESIDENT_DTYPE_CODES["uint8"]: 1,
}

# --- resident kernel-id -> mode binding (F-A2.6) ----------------------------
# The resident DSP dispatcher (helion_resident_kernel_entry) selects a kernel by
# an integer ``mode``, NOT by the kernel-id string -- the string never crosses to
# the DSP. The host dispatcher must therefore translate each resident kernel-id
# to its mode and send it EXPLICITLY; there is no default. Mode 0 is reserved as
# "unset" and is never a valid selector, so a request that would carry it is
# rejected before the RPC rather than dispatched as a silent kernel.
#
# This table is the single source of truth both sides read: the C dispatcher's
# ``mode == N`` branches are rendered from it into the header (as
# ``HELION_RESIDENT_MODE_<KERNEL>`` defines the .c uses instead of literals), and
# a Python<->C consistency test pins the two equal. Adding a resident kernel is a
# one-line edit here that both the host binding and the DSP branch inherit.
RESIDENT_MODE_UNSET = 0  # reserved "unset"; never a valid selector
RESIDENT_KERNEL_MODES = {
    "f_a1_k1_add_scalar": 1,  # K1: out = x + c
    "f_a1_k2_mul_scalar": 2,  # K2: out = x * c
    # F-A3 real GPT-2 layer-0 mlp.c_fc residency chain (resident ABI v3):
    "f_a3_q8_projection_m1": 513,  # K1: resident Q8 fused projection -> pre-bias
    "f_a3_bias_add_f32": 514,  # K2: resident fp32 per-column bias-add -> final
    # F-A4 full GPT-2 layer-0 MLP thin-slice (F-B5.2 single-value contract
    # d80b137d). The chain is 513 -> 514 -> 515 -> 516 -> 517 -> 514 -> 519.
    # c_fc bias (514) is SHAPE-GENERIC and is REUSED for the c_proj bias-add at
    # N=768; c_proj projection (517) is K=3072/N=768 and gets its OWN identity
    # (it reuses the Q8 packed-blob framework but NOT the 513 c_fc identity).
    # Mode 518 is DELETED by F-B5.2 and must never be bound.
    "f_a4_gelu_new_f32": 515,  # GELU-new (tanh approx) fp32 elementwise
    "f_a4_requant_u8": 516,  # fp32[1,N] -> u8 + (azp i32, ascale f32) asymmetric
    "f_a4_cproj_q8_projection_m1": 517,  # c_proj resident Q8 projection (K3072/N768)
    "f_a4_residual_add_f32": 519,  # residual add: fp32 tensor-tensor (x + proj)
    # F-A5 GPT-2 layer-0 M=1 attention + KV thin-slice (F-B6 single-value
    # contract 8cb53c7e). Frozen invoke order:
    #   520 -> 514 -> 521 -> 522 -> 523 -> 524 -> 526 -> 525 -> 514 -> 519.
    # c_attn (520) and attn-c_proj (525) reuse the Q8 packed-blob framework but
    # each carries its OWN identity, distinct from the c_fc (513) and mlp-c_proj
    # (517) projections. The c_attn/c_proj bias-adds REUSE the shape-generic 514;
    # the attention residual REUSES the shape-generic 519 -- no new bias/residual
    # id. Mode 518 stays DELETED (F-B5.2) and must never be bound.
    "f_a5_c_attn_q8_projection_m1": 520,  # c_attn Q8 projection (K768/N2304)
    "f_a5_kv_append_read": 521,  # append decode K/V into fixed slab, read [T+1,H,D]
    "f_a5_qk_scaled": 522,  # QK^T * scale -> scores [H,1,T+1]
    "f_a5_softmax_causal_f32": 523,  # causal fp32 softmax over keys -> probs
    "f_a5_v_aggregate": 524,  # probs @ V -> context [1,H*D]
    "f_a5_attn_cproj_q8_projection_m1": 525,  # attn c_proj Q8 projection (K768/N768)
    "f_a5_ctx_requant_u8": 526,  # context fp32[1,768] -> u8 + (azp i32, ascale f32)
    # F-A6 full GPT-2 layer-0 block decode (F-B7 single-value contract
    # 470fc8c9). The block joins the accepted attention (F-A5) and MLP (F-A4)
    # slices, which needs LayerNorm on device and a requant at each LN->consumer
    # boundary. Frozen 21-invoke order:
    #   528 527 [520 514 521 522 523 524 526 525 514 519] 528 527 [513 514 515
    #   516 517 514 519].
    # 528 is ONE shape-generic LayerNorm reused for BOTH ln_1 and ln_2 (gamma and
    # beta are ordinary operands, no ln_1/ln_2 constant is bound), so there is a
    # single layernorm kernel-id. 527 carries its OWN identity and forwards to the
    # frozen 516 requant numeric core -- it is NEITHER 526 (attention ctx requant,
    # untouched) NOR 516 itself. Mode 518 stays DELETED and must never be bound.
    "f_a6_layernorm_f32": 528,  # shape-generic fp32 LayerNorm (biased var, eps 1e-5)
    "f_a6_ln_requant_u8": 527,  # LN out fp32[1,768] -> u8 envelope, forwards to 516
    # F-A7.3 production-seam prerequisite. 529 is the next unoccupied resident
    # selector after the existing 1/2 and 513-528 bindings (518 stays deleted).
    # It is a semantic twin of production's DEFAULT symmetric per-token bridge,
    # not an alias for asymmetric mode 516.
    "f_a7_symmetric_requant_u8": 529,
}
# the set of selectors the DSP dispatcher actually honors (0 is not among them).
RESIDENT_VALID_MODES = frozenset(RESIDENT_KERNEL_MODES.values())


def resident_mode_for(kernel_id: str) -> int:
    """The DSP mode selector bound to a resident kernel-id.

    Raises ``KeyError`` for an unbound id: there is no default and no mode-0
    path, so a caller can never silently dispatch an unknown kernel as "mode 0".
    """
    return RESIDENT_KERNEL_MODES[kernel_id]


# resident abi-error codes (1000..1999 band, so rc_band -> "abi_error" and the
# host raises DeviceTensorABIError; the kernel never ran, the session survives).
HEX_ERR_RES_UNKNOWN_FD = 1101  # operand fd not registered in this domain
HEX_ERR_RES_STALE_GEN = 1102  # descriptor generation != registry generation
HEX_ERR_RES_OOB = 1103  # [byte_offset, +logical_bytes) exceeds storage_bytes
HEX_ERR_RES_STORAGE_SKEW = 1104  # descriptor storage_bytes != registered size
HEX_ERR_RES_MAP_FAILED = 1105  # HAP_mmap_get failed for the fd
HEX_ERR_RES_BAD_STRIDES = 1106  # non-contiguous / negative strides (unsupported)
HEX_ERR_RES_BAD_DTYPE = 1107  # dtype_code unknown or unsupported for this PoC
HEX_ERR_RES_BAD_RANK = 1108  # rank outside [1, RESIDENT_MAX_RANK]
HEX_ERR_RES_BAD_SHAPE = 1109  # numel*itemsize != logical_bytes, or a negative dim
HEX_ERR_RES_MISALIGNED = 1110  # byte_offset / logical_bytes not a multiple of itemsize
HEX_ERR_RES_CACHE_MAINT = 1111  # DSP dcache invalidate/flush op failed (K3)

# --- resident residency evidence (F-A2.3 item 2) ---------------------------
# The DSP fills this fixed-layout record AFTER it maps each fd and resolves each
# operand, and returns it through a rout buffer on run_resident. The ARM runner
# only TRANSCRIBES these bytes into its JSON reply -- it never authors the
# resolved fd/generation/offset/span or the abi_path itself. Two evidence
# records (e.g. K1's output operand and K2's input operand) are PAIRABLE iff
# their (fd, generation, byte_offset, span) tuples match: that identity is the
# proof that K2 consumed exactly the resident buffer K1 produced, by reference.
RESIDENT_EVIDENCE_ABI_TAG = 0x48524556  # 'HREV' LE magic, i32, DSP-stamped
RESIDENT_EVIDENCE_OPERAND_BYTES = 40  # fd, generation, byte_offset, span, dsp_addr
# F-A3.4: the evidence record carries an INDEXED operand array, not a fixed
# (in0, out) pair. K1 (f_a3_q8_projection_m1) maps in0 (activation) + in1
# (packed weight blob) + in2 (qparam) + out (pre-bias) = 4 operands, which the
# legacy 2-slot 112B record could not hold. The header stays 32B (8-aligned so
# the first operand sub-record starts aligned) and now records BOTH n_operands
# (inputs + output) and n_inputs (so the output is operands[n_operands - 1] and
# the inputs are operands[:n_inputs]). The residency pairing still reads in0
# (first input) and out (last operand).
RESIDENT_EVIDENCE_MAX_OPERANDS = 4  # K1 = 3 inputs + 1 output
# absolute byte offsets of the evidence header + the indexed operand array.
RESIDENT_EVIDENCE_OFF = {
    "magic": 0,  # i32  RESIDENT_EVIDENCE_ABI_TAG, proves the DSP authored it
    "abi_version": 4,  # i32  HELION_RESIDENT_ENTRY_ABI_VERSION echoed by the DSP
    "rc": 8,  # i32  final rc the entrypoint returns
    "mapping_status": 12,  # i32  0 = every fd mapped on the DSP, else map-fail rc
    "mode": 16,  # i64  DSP-authoritative kernel selector (which kernel ran)
    "n_operands": 24,  # i32  count of operand sub-records (inputs + output)
    "n_inputs": 28,  # i32  count of inputs; output = operands[n_operands - 1]
    "operands": 32,  # base of the indexed operand array (8-aligned)
}
RESIDENT_EVIDENCE_BYTES = (
    RESIDENT_EVIDENCE_OFF["operands"]
    + RESIDENT_EVIDENCE_MAX_OPERANDS * RESIDENT_EVIDENCE_OPERAND_BYTES
)
# byte offsets WITHIN an operand sub-record, relative to its base.
RESIDENT_EVIDENCE_OPERAND_OFF = {
    "fd": 0,
    "generation": 8,
    "byte_offset": 16,
    "span": 24,  # logical_bytes the DSP addressed
    "dsp_addr": 32,  # mapped_base + byte_offset; liveness, NOT identity
}


def parse_resident_evidence(buf: bytes) -> dict:
    """Decode a DSP-authored evidence record. The runner transcribes these same
    fields into JSON; the host reads them here to record and pair operands."""
    import struct

    if len(buf) < RESIDENT_EVIDENCE_BYTES:
        raise ValueError(
            f"evidence record is {len(buf)} bytes, need {RESIDENT_EVIDENCE_BYTES}"
        )
    o = RESIDENT_EVIDENCE_OFF

    def i32(off: int) -> int:
        return struct.unpack_from("<i", buf, off)[0]

    def i64(off: int) -> int:
        return struct.unpack_from("<q", buf, off)[0]

    def operand(base: int) -> dict:
        oo = RESIDENT_EVIDENCE_OPERAND_OFF
        return {
            "fd": i64(base + oo["fd"]),
            "generation": i64(base + oo["generation"]),
            "byte_offset": i64(base + oo["byte_offset"]),
            "span": i64(base + oo["span"]),
            "dsp_addr": i64(base + oo["dsp_addr"]),
        }

    n_operands = i32(o["n_operands"])
    n_inputs = i32(o["n_inputs"])
    if n_operands < 1 or n_operands > RESIDENT_EVIDENCE_MAX_OPERANDS:
        raise ValueError(
            f"evidence n_operands={n_operands} out of range "
            f"[1, {RESIDENT_EVIDENCE_MAX_OPERANDS}]"
        )
    if n_inputs < 0 or n_inputs >= n_operands:
        raise ValueError(
            f"evidence n_inputs={n_inputs} inconsistent with "
            f"n_operands={n_operands}"
        )
    operands = [
        operand(o["operands"] + i * RESIDENT_EVIDENCE_OPERAND_BYTES)
        for i in range(n_operands)
    ]
    inputs = operands[:n_inputs]
    return {
        "magic": i32(o["magic"]),
        "abi_version": i32(o["abi_version"]),
        "rc": i32(o["rc"]),
        "mapping_status": i32(o["mapping_status"]),
        "mode": i64(o["mode"]),
        "n_operands": n_operands,
        "n_inputs": n_inputs,
        "operands": operands,
        "inputs": inputs,
        # in0 is the first input; out is always the last operand (the output).
        "in0": inputs[0] if inputs else operands[0],
        "out": operands[-1],
    }


def resident_evidence_identity(operand: dict) -> tuple[int, int, int, int]:
    """The identity tuple two evidence operands must share to be a producer/
    consumer pair -- fd + generation + byte_offset + span. dsp_addr is excluded
    on purpose: it is remapped every invoke and is liveness, not identity."""
    return (
        operand["fd"],
        operand["generation"],
        operand["byte_offset"],
        operand["span"],
    )


ERROR_NAMES = {
    HEX_ERR_ABI_VERSION: "ABI version mismatch (host vs skel)",
    HEX_ERR_OUT_TOO_SHORT: "output buffer shorter than the kernel writes",
    HEX_ERR_BAD_MODE: "unknown mode selector",
    HEX_ERR_IN_TOO_SHORT: "input buffer shorter than the declared shape",
    HEX_ERR_NULL_USED_BUF: "buffer with logical length > 0 arrived NULL",
    HEX_ERR_LEGACY_UNSUPPORTED: "legacy pointer path invoked in a resident-only skel",
    HEX_ERR_RES_UNKNOWN_FD: "resident operand fd not registered",
    HEX_ERR_RES_STALE_GEN: "resident descriptor generation is stale",
    HEX_ERR_RES_OOB: "resident operand range exceeds storage",
    HEX_ERR_RES_STORAGE_SKEW: "resident storage size disagrees with registry",
    HEX_ERR_RES_MAP_FAILED: "resident fd could not be mapped on the DSP",
    HEX_ERR_RES_BAD_STRIDES: "resident operand strides are not contiguous",
    HEX_ERR_RES_BAD_DTYPE: "resident operand dtype unknown or unsupported",
    HEX_ERR_RES_BAD_RANK: "resident operand rank outside supported range",
    HEX_ERR_RES_BAD_SHAPE: "resident operand shape disagrees with byte length",
    HEX_ERR_RES_MISALIGNED: "resident byte fields not aligned to element size",
    HEX_ERR_RES_CACHE_MAINT: "resident DSP dcache maintenance op failed",
}

# --- dtype rules -------------------------------------------------------------
# bits per element on the wire. int4 is sub-byte and is the reason the wire unit
# has to be bytes rather than elements: two nibbles share a byte.
DTYPE_BITS = {
    "fp32": 32,
    "fp16": 16,
    "int32": 32,
    "int8": 8,
    "uint8": 8,
    "int4": 4,
}

# byte-multiple each dtype's wire length must satisfy (fp32 -> 4, fp16 -> 2,
# int8/int4 -> 1). Catches a length that is element-counted for a multi-byte
# dtype, and keeps HVX alignment assumptions honest.
DTYPE_BYTE_MULTIPLE = {
    "fp32": 4,
    "int32": 4,
    "fp16": 2,
    "int8": 1,
    "uint8": 1,
    "int4": 1,
}


def rc_band(rc: int) -> str:
    """Name the band an rc belongs to -- so reports cannot misfile one."""
    if rc == HEX_OK:
        return "ok"
    if KERNEL_STATUS_MIN <= rc <= KERNEL_STATUS_MAX:
        return "kernel_status"
    if ABI_ERROR_MIN <= rc <= ABI_ERROR_MAX:
        return "abi_error"
    return "unknown"


def wire_bytes_for(dtype: str, numel: int) -> int:
    """Bytes this dtype/element-count occupies on the wire.

    int4 packs two elements per byte, so an odd count rounds up -- that ceil is
    exactly the ``bytes == ceil(numel/2)`` rule the ABI mandates.
    """
    if dtype not in DTYPE_BITS:
        raise KeyError(f"unknown ABI dtype: {dtype!r} (known: {sorted(DTYPE_BITS)})")
    if numel < 0:
        raise ValueError(f"numel must be >= 0, got {numel}")
    bits = DTYPE_BITS[dtype]
    if bits >= 8:
        return numel * (bits // 8)
    return (numel + 1) // 2


def render_c_header() -> str:
    """Render the C view of these constants.

    The skel wrapper must agree with the host on version and error codes, and
    the only way to guarantee that is to generate one side from the other. This
    module is the source; ``helion_hexagon_abi.h`` is the rendered artifact, and
    a test asserts the checked-in file still matches -- so drift fails at test
    time rather than as a wrong number on the board.
    """
    errs = "\n".join(
        f"#define {name:<24} {value:<7} /* {ERROR_NAMES[value]} */"
        for name, value in (
            ("HEX_ERR_ABI_VERSION", HEX_ERR_ABI_VERSION),
            ("HEX_ERR_OUT_TOO_SHORT", HEX_ERR_OUT_TOO_SHORT),
            ("HEX_ERR_BAD_MODE", HEX_ERR_BAD_MODE),
            ("HEX_ERR_IN_TOO_SHORT", HEX_ERR_IN_TOO_SHORT),
            ("HEX_ERR_NULL_USED_BUF", HEX_ERR_NULL_USED_BUF),
            ("HEX_ERR_LEGACY_UNSUPPORTED", HEX_ERR_LEGACY_UNSUPPORTED),
        )
    )
    res_errs = "\n".join(
        f"#define {name:<26} {value:<7} /* {ERROR_NAMES[value]} */"
        for name, value in (
            ("HEX_ERR_RES_UNKNOWN_FD", HEX_ERR_RES_UNKNOWN_FD),
            ("HEX_ERR_RES_STALE_GEN", HEX_ERR_RES_STALE_GEN),
            ("HEX_ERR_RES_OOB", HEX_ERR_RES_OOB),
            ("HEX_ERR_RES_STORAGE_SKEW", HEX_ERR_RES_STORAGE_SKEW),
            ("HEX_ERR_RES_MAP_FAILED", HEX_ERR_RES_MAP_FAILED),
            ("HEX_ERR_RES_BAD_STRIDES", HEX_ERR_RES_BAD_STRIDES),
            ("HEX_ERR_RES_BAD_DTYPE", HEX_ERR_RES_BAD_DTYPE),
            ("HEX_ERR_RES_BAD_RANK", HEX_ERR_RES_BAD_RANK),
            ("HEX_ERR_RES_BAD_SHAPE", HEX_ERR_RES_BAD_SHAPE),
            ("HEX_ERR_RES_MISALIGNED", HEX_ERR_RES_MISALIGNED),
            ("HEX_ERR_RES_CACHE_MAINT", HEX_ERR_RES_CACHE_MAINT),
        )
    )
    # resident kernel-id -> mode selector: the C dispatcher switches on these
    # defines instead of bare literals, so its branches cannot drift from the
    # host binding. Rendered from RESIDENT_KERNEL_MODES (source of truth).
    modes = "\n".join(
        [f"#define HELION_RESIDENT_MODE_UNSET {RESIDENT_MODE_UNSET}"]
        + [
            f"#define HELION_RESIDENT_MODE_{kid.upper():<20} {mode}"
            for kid, mode in RESIDENT_KERNEL_MODES.items()
        ]
    )
    # dtype_code defines: the runner maps a wire dtype string to one of these,
    # the DSP validator switches on it. Rendered from RESIDENT_DTYPE_CODES so the
    # C names cannot drift from the Python source of truth.
    dtype_codes = "\n".join(
        f"#define HELION_RESIDENT_DTYPE_{name.upper():<6} {code}"
        for name, code in RESIDENT_DTYPE_CODES.items()
    )
    # itemsize mirror, keyed by dtype_code, for the layout validator. int4 is
    # deliberately absent (sub-byte, out of PoC scope): 0 means "no whole-byte
    # itemsize -> unsupported dtype", which the validator rejects.
    itemsize_rows = " \\\n".join(
        f"    {RESIDENT_DTYPE_ITEMSIZE.get(code, 0)}, /* code {code} = {name} */"
        for name, code in sorted(RESIDENT_DTYPE_CODES.items(), key=lambda kv: kv[1])
    )
    # descriptor field byte offsets: one source for runner pack, DSP resolve, DSP
    # validate. Magic numbers in three files was the F-A2.2 foot-gun.
    offsets = "\n".join(
        f"#define {name:<34} {off}"
        for name, off in (
            ("HELION_RESIDENT_DESC_OFF_FD", 0),
            ("HELION_RESIDENT_DESC_OFF_GENERATION", 8),
            ("HELION_RESIDENT_DESC_OFF_STORAGE_BYTES", 16),
            ("HELION_RESIDENT_DESC_OFF_BYTE_OFFSET", 24),
            ("HELION_RESIDENT_DESC_OFF_LOGICAL_BYTES", 32),
            ("HELION_RESIDENT_DESC_OFF_DTYPE_CODE", 40),
            ("HELION_RESIDENT_DESC_OFF_RANK", 44),
            ("HELION_RESIDENT_DESC_OFF_SHAPE", 48),
            ("HELION_RESIDENT_DESC_OFF_STRIDES", 80),
        )
    )
    # residency evidence record: the DSP fills it, the runner transcribes it.
    eo = RESIDENT_EVIDENCE_OFF
    eoo = RESIDENT_EVIDENCE_OPERAND_OFF
    evidence = "\n".join(
        [
            f"#define HELION_RESIDENT_EVIDENCE_ABI_TAG   {RESIDENT_EVIDENCE_ABI_TAG}",
            f"#define HELION_RESIDENT_EVIDENCE_BYTES     {RESIDENT_EVIDENCE_BYTES}",
            f"#define HELION_RESIDENT_EVIDENCE_MAX_OPERANDS {RESIDENT_EVIDENCE_MAX_OPERANDS}",
            f"#define HELION_RESIDENT_EVIDENCE_OPERAND_BYTES {RESIDENT_EVIDENCE_OPERAND_BYTES}",
        ]
        + [
            f"#define HELION_RESIDENT_EVI_OFF_{name.upper():<15} {off}"
            for name, off in eo.items()
        ]
        + [
            f"#define HELION_RESIDENT_EVI_OP_OFF_{name.upper():<12} {off}"
            for name, off in eoo.items()
        ]
    )
    return f"""/* GENERATED from helion/_compiler/qualcomm/device/abi.py -- DO NOT EDIT.
 * Regenerate: python -c "from helion._compiler.qualcomm.device import abi; \\
 *   print(abi.render_c_header(), end='')" > helion_hexagon_abi.h
 * A test asserts this file still matches the Python source, so host/skel
 * constants cannot drift apart silently.
 */
#ifndef HELION_HEXAGON_ABI_H
#define HELION_HEXAGON_ABI_H

#define HELION_HEXAGON_ABI_VERSION {ABI_VERSION}
#define HELION_HEXAGON_NUM_INPUTS  {ABI_NUM_INPUTS}
#define HELION_HEXAGON_NUM_OUTPUTS {ABI_NUM_OUTPUTS}

#define HEX_OK                   {HEX_OK}
{errs}

/* resident FD+offset entrypoint (F-A2.2) */
#define HELION_RESIDENT_ENTRY_ABI_VERSION {RESIDENT_ENTRY_ABI_VERSION}
#define HELION_RESIDENT_OPERAND_DESC_BYTES {RESIDENT_OPERAND_DESC_BYTES}
#define HELION_RESIDENT_MAX_RANK {RESIDENT_MAX_RANK}
{res_errs}

/* resident kernel-id -> DSP mode selector (F-A2.6). The resident dispatcher
 * selects a kernel by mode, not by the kernel-id string; mode 0 is "unset" and
 * is never a valid selector. These defines are the single source both the host
 * binding and the DSP dispatcher read. */
{modes}

/* resident descriptor: dtype codes (runner writes, DSP validates) */
{dtype_codes}

/* resident descriptor: itemsize by dtype_code (0 = unsupported dtype). Indexed
 * by the dtype_code read off the descriptor. */
#define HELION_RESIDENT_DTYPE_ITEMSIZE_TABLE {{ \\
{itemsize_rows} \\
}}

/* resident descriptor: field byte offsets (little-endian, 112-byte struct) */
{offsets}

/* resident residency evidence (F-A2.3 item 2, widened F-A3.4): the DSP fills
 * this record after mapping+resolving each operand; the runner only transcribes
 * it. magic proves DSP authorship; the indexed operand array (n_operands entries,
 * the first n_inputs are inputs, the last is the output) carries the resolved
 * fd/generation/byte_offset/span that make a producer/consumer pair provable. */
{evidence}

#endif /* HELION_HEXAGON_ABI_H */
"""


@dataclass(frozen=True)
class MarshalSpec:
    """One dispatch buffer's declared marshaling contract (bytes).

    ``numel`` and ``dtype`` describe the logical tensor; ``wire_bytes`` is what
    is actually handed to the transport. Declaring all three lets the assert
    check them against each other, which is what catches an element count passed
    where a byte count belongs.
    """

    name: str
    dtype: str
    numel: int
    wire_bytes: int
    writes: bool = False
