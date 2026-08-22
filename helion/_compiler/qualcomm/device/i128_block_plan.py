"""I128 mode-533 single-block bundle and scratch layout contract."""

from __future__ import annotations

from dataclasses import dataclass
import struct
from typing import Final


I128_KERNEL_ID: Final = "f_i128_gpt2_block_q8_m1"
I128_MODE: Final = 533
I128_PLAN_VERSION: Final = 3
I128_LAYER_COUNT: Final = 12
I128_BLOCK_TOPOLOGY: Final = (
    "ln1",
    "ln1_requant",
    "c_attn_projection",
    "c_attn_bias",
    "k_shadow_append",
    "v_shadow_append",
    "qk_scaled",
    "softmax",
    "v_aggregate",
    "ctx_requant",
    "attn_cproj_projection",
    "attn_cproj_bias",
    "residual1",
    "ln2",
    "ln2_requant",
    "c_fc_projection",
    "c_fc_bias",
    "gelu",
    "gelu_requant",
    "mlp_cproj_projection",
    "mlp_cproj_bias",
    "residual2",
)
I128_BLOCK_OP_COUNT: Final = len(I128_BLOCK_TOPOLOGY)
I128_HEADER_BYTES: Final = 256
I128_ALIGNMENT: Final = 64
I128_ROW_ELEMENTS: Final = 768
I128_SCALAR_BYTES: Final = 4
I128_HIDDEN_BYTES: Final = I128_ROW_ELEMENTS * I128_SCALAR_BYTES
I128_KV_CAPACITY: Final = 128
I128_BUNDLE_MAGIC: Final = b"I128BLK1"
I128_STATE_MAGIC: Final = b"I128STA1"
I128_EPS: Final = 1.0e-5
I128_ATTN_HEADS: Final = 12
I128_ATTN_HEAD_DIM: Final = 64
I128_ATTN_SCALE: Final = 0.125
I128_KV_SLAB_BYTES: Final = I128_KV_CAPACITY * I128_HIDDEN_BYTES
I128_ATTN_WORKSPACE_BYTES: Final = (
    I128_KV_CAPACITY * I128_ATTN_HEADS * I128_SCALAR_BYTES
)

I131_KERNEL_ID: Final = "f_i131_gpt2_block_q8_m1_profile"
I131_MODE: Final = 534
I131_PROFILE_MAGIC: Final = b"I131PRF1"
I131_PROFILE_VERSION: Final = 1
I131_PROFILE_CLOCK_PCYCLES: Final = 1
I131_PROFILE_CALIBRATION_COUNT: Final = 13
I131_PROFILE_BOUNDARY_NAMES: Final = (
    "native_entry",
    "validated",
    "ln1_requant_done",
    "qkv_projection_bias_done",
    "kv_shadow_done",
    "qk_softmax_v_done",
    "ctx_requant_done",
    "attn_projection_residual_done",
    "ln2_requant_done",
    "fc_bias_done",
    "gelu_requant_done",
    "mlp_projection_residual_done",
    "commit_done",
)
I131_PROFILE_BOUNDARY_COUNT: Final = len(I131_PROFILE_BOUNDARY_NAMES)
I131_PROFILE_STAGE_NAMES: Final = (
    "preflight_hidden_validation",
    "ln1_requant",
    "qkv_projection_bias",
    "kv_shadow",
    "qk_softmax_v",
    "ctx_requant",
    "attn_projection_residual",
    "ln2_requant",
    "fc_bias",
    "gelu_requant",
    "mlp_projection_residual",
    "commit",
)
I131_PROFILE_SCHEMA: Final = 1
I131_PROFILE_HEADER_BYTES: Final = 48
I131_PROFILE_BYTES: Final = 256
I131_PACKET_BYTES: Final = I128_HIDDEN_BYTES + I131_PROFILE_BYTES
I131_PROFILE_GROUP_BOUNDARIES: Final = (
    ("preflight_hidden_validation", 0, 1),
    ("ln1", 1, 2),
    ("qkv", 2, 4),
    ("attention", 4, 6),
    ("attn_projection_residual", 6, 7),
    ("ln2", 7, 8),
    ("fc_gelu", 8, 10),
    ("mlp_projection_residual", 10, 11),
    ("commit", 11, 12),
)

_I131_PROFILE_HEADER = struct.Struct("<8s10I")


@dataclass(frozen=True, slots=True)
class I131ProfileRecord:
    layer_index: int
    position: int
    calibration_stamps: tuple[int, ...]
    boundary_stamps: tuple[int, ...]

    @property
    def calibration_deltas(self) -> tuple[int, ...]:
        return tuple(
            right - left
            for left, right in zip(
                self.calibration_stamps, self.calibration_stamps[1:]
            )
        )

    @property
    def group_cycles(self) -> dict[str, int]:
        return {
            name: self.boundary_stamps[end] - self.boundary_stamps[begin]
            for name, begin, end in I131_PROFILE_GROUP_BOUNDARIES
        }

    @property
    def stage_cycles(self) -> dict[str, int]:
        return {
            name: right - left
            for name, left, right in zip(
                I131_PROFILE_STAGE_NAMES,
                self.boundary_stamps,
                self.boundary_stamps[1:],
            )
        }

    @property
    def total_cycles(self) -> int:
        return self.boundary_stamps[-1] - self.boundary_stamps[0]


def parse_i131_profile_record(raw: bytes) -> I131ProfileRecord:
    """Parse one success-only mode-534 DSP pcycle record."""

    if type(raw) is not bytes or len(raw) != I131_PROFILE_BYTES:
        raise ValueError("I131 profile record byte length refused")
    (
        magic,
        version,
        record_bytes,
        mode,
        clock,
        layer_index,
        position,
        calibration_count,
        boundary_count,
        schema,
        status,
    ) = _I131_PROFILE_HEADER.unpack_from(raw)
    expected = (
        I131_PROFILE_MAGIC,
        I131_PROFILE_VERSION,
        I131_PROFILE_BYTES,
        I131_MODE,
        I131_PROFILE_CLOCK_PCYCLES,
        layer_index,
        position,
        I131_PROFILE_CALIBRATION_COUNT,
        I131_PROFILE_BOUNDARY_COUNT,
        I131_PROFILE_SCHEMA,
        0,
    )
    if (
        (magic, version, record_bytes, mode, clock, layer_index, position,
         calibration_count, boundary_count, schema, status) != expected
        or not 0 <= layer_index < I128_LAYER_COUNT
        or not 0 <= position < I128_KV_CAPACITY
    ):
        raise ValueError("I131 profile header refused")
    calibration = struct.unpack_from(
        f"<{I131_PROFILE_CALIBRATION_COUNT}Q", raw, I131_PROFILE_HEADER_BYTES
    )
    boundary_offset = (
        I131_PROFILE_HEADER_BYTES + I131_PROFILE_CALIBRATION_COUNT * 8
    )
    boundaries = struct.unpack_from(
        f"<{I131_PROFILE_BOUNDARY_COUNT}Q", raw, boundary_offset
    )
    if any(right < left for left, right in zip(calibration, calibration[1:])):
        raise ValueError("I131 calibration pcycles are not monotonic")
    if any(right < left for left, right in zip(boundaries, boundaries[1:])):
        raise ValueError("I131 boundary pcycles are not monotonic")
    return I131ProfileRecord(layer_index, position, calibration, boundaries)

I128_WEIGHT_GEOMETRY: Final = {
    "c_attn_weight": (768, 2304),
    "attn_cproj_weight": (768, 768),
    "c_fc_weight": (768, 3072),
    "mlp_cproj_weight": (3072, 768),
}


def _align(value: int) -> int:
    return (value + I128_ALIGNMENT - 1) & ~(I128_ALIGNMENT - 1)


def _layout(
    start: int, specs: tuple[tuple[str, int], ...]
) -> tuple[tuple[tuple[str, int, int], ...], int]:
    cursor = start
    result = []
    for name, span in specs:
        cursor = _align(cursor)
        result.append((name, cursor, span))
        cursor += span
    return tuple(result), _align(cursor)


I128_BUNDLE_SPECS: Final = (
    ("c_attn_weight", 1_824_896),
    ("c_attn_bias", 9_216),
    ("attn_cproj_weight", 608_384),
    ("attn_cproj_bias", 3_072),
    ("c_fc_weight", 2_433_152),
    ("c_fc_bias", 12_288),
    ("mlp_cproj_weight", 2_433_152),
    ("mlp_cproj_bias", 3_072),
    ("ln1_gamma", 3_072),
    ("ln1_beta", 3_072),
    ("ln2_gamma", 3_072),
    ("ln2_beta", 3_072),
)
I128_BUNDLE_LAYOUT, I128_BUNDLE_BYTES = _layout(
    I128_HEADER_BYTES, I128_BUNDLE_SPECS
)

# Deliberately non-aliasing first implementation. This preserves the accepted
# 22-op arithmetic order and makes failure/poison tests unambiguous. A later
# interval-colouring optimization may reduce the arena, but it must derive from
# this single ledger rather than introduce a second hand-maintained layout.
I128_SCRATCH_SPECS: Final = (
    ("ln1", 3_072),
    ("ln1_envelope", 776),
    ("qkv_pre_bias", 9_216),
    ("qkv", 9_216),
    ("scores", I128_ATTN_WORKSPACE_BYTES),
    ("probabilities", I128_ATTN_WORKSPACE_BYTES),
    ("context", 3_072),
    ("context_envelope", 776),
    ("attn_pre_bias", 3_072),
    ("attn_out", 3_072),
    ("residual1", 3_072),
    ("ln2", 3_072),
    ("ln2_envelope", 776),
    ("fc_pre_bias", 12_288),
    ("fc", 12_288),
    ("gelu", 12_288),
    ("gelu_envelope", 3_080),
    ("mlp_pre_bias", 3_072),
    ("mlp_out", 3_072),
    # The final residual is staged here. External output is written only after
    # every primitive succeeds and persistent K/V can be committed atomically.
    ("next_hidden_staging", 3_072),
    # Full-capacity shadows are mandatory for failure atomicity: QK/Vagg read
    # these copies plus the candidate row; persistent K/V receive only the two
    # final 3,072-byte row commits after every preceding primitive succeeds.
    ("shadow_key_slab", I128_KV_SLAB_BYTES),
    ("shadow_value_slab", I128_KV_SLAB_BYTES),
)
I128_MUTABLE_PREFIX, _I128_SCRATCH_START = _layout(
    I128_HEADER_BYTES,
    (("key_slab", I128_KV_SLAB_BYTES), ("value_slab", I128_KV_SLAB_BYTES)),
)
I128_SCRATCH_LAYOUT, I128_MUTABLE_LAYER_BYTES = _layout(
    _I128_SCRATCH_START, I128_SCRATCH_SPECS
)
I128_MUTABLE_LAYOUT: Final = I128_MUTABLE_PREFIX + I128_SCRATCH_LAYOUT

_BUNDLE_PREFIX = struct.Struct("<8sIIIII")
_STATE_HEADER = struct.Struct("<8sIIIIII")


@dataclass(frozen=True, slots=True)
class I128BlockPlan:
    layer_index: int
    capacity: int
    hidden_size: int
    bundle_bytes: int
    mutable_bytes: int

    def validate(self) -> None:
        if (
            type(self.layer_index) is not int
            or not 0 <= self.layer_index < I128_LAYER_COUNT
            or type(self.capacity) is not int
            or self.capacity != I128_KV_CAPACITY
            or type(self.hidden_size) is not int
            or self.hidden_size != I128_ROW_ELEMENTS
            or self.bundle_bytes != I128_BUNDLE_BYTES
            or self.mutable_bytes != I128_MUTABLE_LAYER_BYTES
        ):
            raise ValueError("I128 block plan refused")

    def bundle_header(self) -> bytes:
        self.validate()
        raw = _BUNDLE_PREFIX.pack(
            I128_BUNDLE_MAGIC,
            I128_PLAN_VERSION,
            self.layer_index,
            self.hidden_size,
            self.bundle_bytes,
            len(I128_BUNDLE_LAYOUT),
        )
        raw += b"".join(
            struct.pack("<II", offset, span)
            for _name, offset, span in I128_BUNDLE_LAYOUT
        )
        return raw + bytes(I128_HEADER_BYTES - len(raw))

    def state_header(self, committed_length: int) -> bytes:
        self.validate()
        if (
            type(committed_length) is not int
            or not 0 <= committed_length <= self.capacity
        ):
            raise ValueError("I128 committed length refused")
        raw = _STATE_HEADER.pack(
            I128_STATE_MAGIC,
            I128_PLAN_VERSION,
            self.layer_index,
            self.capacity,
            self.hidden_size,
            self.mutable_bytes,
            committed_length,
        )
        return raw + bytes(I128_HEADER_BYTES - len(raw))


def validate_headers_for_position(
    bundle: bytes, state: bytes, position: int
) -> None:
    """Validate immutable/mutable headers before any mode-533 write."""

    if (
        type(bundle) is not bytes
        or len(bundle) != I128_HEADER_BYTES
        or type(state) is not bytes
        or len(state) != I128_HEADER_BYTES
        or type(position) is not int
        or not 0 <= position < I128_KV_CAPACITY
    ):
        raise ValueError("I128 headers refused")
    prefix = _BUNDLE_PREFIX.unpack_from(bundle)
    expected_prefix = (
        I128_BUNDLE_MAGIC,
        I128_PLAN_VERSION,
        prefix[2],
        I128_ROW_ELEMENTS,
        I128_BUNDLE_BYTES,
        len(I128_BUNDLE_LAYOUT),
    )
    state_values = _STATE_HEADER.unpack_from(state)
    expected_state = (
        I128_STATE_MAGIC,
        I128_PLAN_VERSION,
        prefix[2],
        I128_KV_CAPACITY,
        I128_ROW_ELEMENTS,
        I128_MUTABLE_LAYER_BYTES,
        position,
    )
    table_start = _BUNDLE_PREFIX.size
    table_end = table_start + len(I128_BUNDLE_LAYOUT) * 8
    table = tuple(
        struct.unpack_from("<II", bundle, table_start + index * 8)
        for index in range(len(I128_BUNDLE_LAYOUT))
    )
    expected_table = tuple(
        (offset, span) for _name, offset, span in I128_BUNDLE_LAYOUT
    )
    if (
        prefix != expected_prefix
        or not 0 <= prefix[2] < I128_LAYER_COUNT
        or state_values != expected_state
        or table != expected_table
        or any(bundle[table_end:])
        or any(state[_STATE_HEADER.size:])
    ):
        raise ValueError("I128 headers refused")


def validate_layout_ledger() -> None:
    """Fail closed if any declared range overlaps, misaligns, or drifts."""

    if (
        I128_BUNDLE_BYTES != 7_339_776
        or I128_KV_SLAB_BYTES != 393_216
        or I128_ATTN_WORKSPACE_BYTES != 6_144
        or I128_MUTABLE_LAYER_BYTES != 1_673_984
        or I128_MUTABLE_LAYER_BYTES * I128_LAYER_COUNT != 20_087_808
        or len(I128_BUNDLE_LAYOUT) != len(I128_BUNDLE_SPECS)
        or len(I128_SCRATCH_LAYOUT) != len(I128_SCRATCH_SPECS)
    ):
        raise ValueError("I128 layout size drift")
    for layout, total in (
        (I128_BUNDLE_LAYOUT, I128_BUNDLE_BYTES),
        (I128_MUTABLE_LAYOUT, I128_MUTABLE_LAYER_BYTES),
    ):
        end = I128_HEADER_BYTES
        names = set()
        for name, offset, span in layout:
            if (
                name in names
                or offset % I128_ALIGNMENT
                or offset < end
                or type(span) is not int
                or span <= 0
                or offset + span > total
            ):
                raise ValueError("I128 layout range refused")
            names.add(name)
            end = offset + span


def render_i128_block_plan_header() -> str:
    """Render the C-side mode-533 constants from this sole layout source."""

    bundle_sections = "\n".join(
        f"#define HELION_I128_{name.upper()}_{kind} {value}"
        for name, offset, span in I128_BUNDLE_LAYOUT
        for kind, value in (("OFFSET", offset), ("SPAN", span))
    )
    mutable_sections = "\n".join(
        f"#define HELION_I128_{name.upper()}_{kind} {value}"
        for name, offset, span in I128_MUTABLE_LAYOUT
        for kind, value in (("OFFSET", offset), ("SPAN", span))
    )
    weight_geometry = "\n".join(
        f"#define HELION_I128_{name.upper()}_{axis} {value}"
        for name, geometry in I128_WEIGHT_GEOMETRY.items()
        for axis, value in zip(("K", "N"), geometry)
    )
    profile_magic = int.from_bytes(I131_PROFILE_MAGIC, "little")
    bundle_magic = int.from_bytes(I128_BUNDLE_MAGIC, "little")
    state_magic = int.from_bytes(I128_STATE_MAGIC, "little")
    return f"""/* Generated by i128_block_plan.render_i128_block_plan_header. */
#ifndef HELION_I128_BLOCK_PLAN_H
#define HELION_I128_BLOCK_PLAN_H
#define HELION_I128_PLAN_VERSION {I128_PLAN_VERSION}
#define HELION_I128_LAYER_COUNT {I128_LAYER_COUNT}
#define HELION_I128_BLOCK_OP_COUNT {I128_BLOCK_OP_COUNT}
#define HELION_I128_HEADER_BYTES {I128_HEADER_BYTES}
#define HELION_I128_BUNDLE_BYTES {I128_BUNDLE_BYTES}
#define HELION_I128_MUTABLE_BYTES {I128_MUTABLE_LAYER_BYTES}
#define HELION_I128_HIDDEN_BYTES {I128_HIDDEN_BYTES}
#define HELION_I128_KV_CAPACITY {I128_KV_CAPACITY}
#define HELION_I128_HIDDEN_SIZE {I128_ROW_ELEMENTS}
#define HELION_I128_EPS 1.0e-5f
#define HELION_I128_ATTN_HEADS {I128_ATTN_HEADS}
#define HELION_I128_ATTN_HEAD_DIM {I128_ATTN_HEAD_DIM}
#define HELION_I128_ATTN_SCALE {I128_ATTN_SCALE}f
#define HELION_I131_PROFILE_MODE {I131_MODE}
#define HELION_I131_PROFILE_VERSION {I131_PROFILE_VERSION}
#define HELION_I131_PROFILE_CLOCK_PCYCLES {I131_PROFILE_CLOCK_PCYCLES}
#define HELION_I131_PROFILE_CALIBRATION_COUNT {I131_PROFILE_CALIBRATION_COUNT}
#define HELION_I131_PROFILE_BOUNDARY_COUNT {I131_PROFILE_BOUNDARY_COUNT}
#define HELION_I131_PROFILE_SCHEMA {I131_PROFILE_SCHEMA}
#define HELION_I131_PROFILE_HEADER_BYTES {I131_PROFILE_HEADER_BYTES}
#define HELION_I131_PROFILE_BYTES {I131_PROFILE_BYTES}
#define HELION_I131_PACKET_BYTES {I131_PACKET_BYTES}
#define HELION_I131_PROFILE_MAGIC_U64 0x{profile_magic:016x}ULL
#define HELION_I128_BUNDLE_SECTION_COUNT {len(I128_BUNDLE_LAYOUT)}
#define HELION_I128_BUNDLE_MAGIC_U64 0x{bundle_magic:016x}ULL
#define HELION_I128_STATE_MAGIC_U64 0x{state_magic:016x}ULL
#define HELION_I128_BUNDLE_VERSION_OFFSET 8
#define HELION_I128_BUNDLE_LAYER_OFFSET 12
#define HELION_I128_BUNDLE_HIDDEN_OFFSET 16
#define HELION_I128_BUNDLE_TOTAL_OFFSET 20
#define HELION_I128_BUNDLE_COUNT_OFFSET 24
#define HELION_I128_BUNDLE_TABLE_OFFSET 28
#define HELION_I128_STATE_VERSION_OFFSET 8
#define HELION_I128_STATE_LAYER_OFFSET 12
#define HELION_I128_STATE_CAPACITY_OFFSET 16
#define HELION_I128_STATE_HIDDEN_OFFSET 20
#define HELION_I128_STATE_TOTAL_OFFSET 24
#define HELION_I128_STATE_COMMITTED_OFFSET 28
#define HELION_I128_STATE_PREFIX_BYTES {_STATE_HEADER.size}
#define HELION_I128_KV_ROW_BYTES {I128_HIDDEN_BYTES}
{bundle_sections}
{weight_geometry}
{mutable_sections}
#endif /* HELION_I128_BLOCK_PLAN_H */
"""


validate_layout_ledger()
