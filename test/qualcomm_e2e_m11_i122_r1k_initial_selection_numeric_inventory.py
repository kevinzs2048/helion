"""I122 code-level inventory for selection-index zero numeric closure."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, NoReturn


SCHEMA: Final = "qualcomm-e2e-m11-i122-r1k-initial-selection-inventory-v1"
STATUS: Final = "INITIAL_SELECTION_GAP_LOCALIZED_HOST_ONLY"
PURPOSE: Final = "M11-R1K-FULL16-INITIAL-SELECTION-NUMERIC-CLOSURE"
REFUSAL: Final = "i122 r1k initial selection numeric inventory refused"
PROMPT_LENGTH: Final = 7
LAYERS: Final = 12
LAYER_TAPS: Final = ("A", "B", "C")
HIDDEN_ELEMENTS: Final = 768
VOCAB_ELEMENTS: Final = 50_257
ELEMENT_BYTES: Final = 4
LAYER_COORDINATE_COUNT: Final = LAYERS * len(LAYER_TAPS)
SELECTION_COORDINATE_COUNT: Final = 2
TOTAL_COORDINATE_COUNT: Final = (
    LAYER_COORDINATE_COUNT + SELECTION_COORDINATE_COUNT
)
LAYER_PACKET_BYTES: Final = LAYER_COORDINATE_COUNT * HIDDEN_ELEMENTS * ELEMENT_BYTES
SELECTION_PACKET_BYTES: Final = (
    HIDDEN_ELEMENTS + VOCAB_ELEMENTS
) * ELEMENT_BYTES
TOTAL_CAPTURE_BYTES: Final = LAYER_PACKET_BYTES + SELECTION_PACKET_BYTES
EXISTING_I121_MATERIALIZATIONS: Final = 30
ADDITIONAL_MATERIALIZATION_BUDGET: Final = 2
TARGET_TOTAL_MATERIALIZATIONS: Final = (
    EXISTING_I121_MATERIALIZATIONS + ADDITIONAL_MATERIALIZATION_BUDGET
)


class I122InitialSelectionInventoryError(RuntimeError):
    """The initial-selection inventory or source audit failed closed."""


@dataclass(frozen=True, slots=True)
class InitialSelectionCoordinate:
    ordinal: int
    selection_index: int
    stage: str
    layer: int | None
    tap: str
    shape: tuple[int, int]
    owner_now: str
    target_capture_owner: str
    byte_count: int


@dataclass(frozen=True, slots=True)
class InitialSelectionNumericInventory:
    schema: str
    status: str
    purpose: str
    selection_index: int
    prompt_length: int
    generation_input: str
    imported_final_hidden_semantics: str
    generation_reapplies_ln_f: bool
    selection_operation: str
    lm_head_weight_ownership: str
    logits_ownership_now: str
    current_route_is_complete_board_e2e: bool
    full_prefill_provenance_required: bool
    coordinates: tuple[InitialSelectionCoordinate, ...]
    layer_coordinate_count: int
    selection_coordinate_count: int
    total_coordinate_count: int
    layer_packet_bytes: int
    selection_packet_bytes: int
    total_capture_bytes: int
    additional_materialization_budget: int
    target_total_materializations: int
    reference_oracle: str
    board_capture_seam: str
    formal_merge_target: str
    board_run_authorized: bool


def _fail() -> NoReturn:
    raise I122InitialSelectionInventoryError(REFUSAL) from None


def canonical_coordinates() -> tuple[InitialSelectionCoordinate, ...]:
    records: list[InitialSelectionCoordinate] = []
    for layer in range(LAYERS):
        for tap in LAYER_TAPS:
            records.append(InitialSelectionCoordinate(
                ordinal=len(records),
                selection_index=0,
                stage="PREFILL_TERMINAL_ROW",
                layer=layer,
                tap=tap,
                shape=(1, HIDDEN_ELEMENTS),
                owner_now="HOST_CANONICAL_PREFIX_EXECUTOR",
                target_capture_owner="DSP_SAME_SESSION_PREFIX_EXECUTOR",
                byte_count=HIDDEN_ELEMENTS * ELEMENT_BYTES,
            ))
    records.append(InitialSelectionCoordinate(
        ordinal=len(records),
        selection_index=0,
        stage="POST_LN_F_FINAL_HIDDEN",
        layer=None,
        tap="LN_F",
        shape=(1, HIDDEN_ELEMENTS),
        owner_now="IMPORTED_IMMUTABLE_HOST_STATE",
        target_capture_owner="DSP_SAME_SESSION_PREFIX_EXECUTOR",
        byte_count=HIDDEN_ELEMENTS * ELEMENT_BYTES,
    ))
    records.append(InitialSelectionCoordinate(
        ordinal=len(records),
        selection_index=0,
        stage="LM_HEAD_LOGITS",
        layer=None,
        tap="LOGITS",
        shape=(1, VOCAB_ELEMENTS),
        owner_now="HOST_NUMPY_MATMUL",
        target_capture_owner="DSP_SAME_SESSION_LM_HEAD",
        byte_count=VOCAB_ELEMENTS * ELEMENT_BYTES,
    ))
    return tuple(records)


def _ordered(source: str, markers: tuple[str, ...]) -> bool:
    cursor = -1
    for marker in markers:
        cursor = source.find(marker, cursor + 1)
        if cursor < 0:
            return False
    return True


def audit_current_sources(
    *,
    canonical_prefix_source: str,
    generation_source: str,
    selector_source: str,
    final_ln_source: str,
    lm_head_property_source: str,
) -> InitialSelectionNumericInventory:
    """Bind the inventory to the current concrete computation order."""

    try:
        exact = (
            all(
                type(value) is str and value
                for value in (
                    canonical_prefix_source,
                    generation_source,
                    selector_source,
                    final_ln_source,
                    lm_head_property_source,
                )
            )
            and _ordered(
                canonical_prefix_source,
                (
                    "experimental_canonical_prefix_final_layer_norm(current)",
                    "normalized[-1:, :]",
                    "final_hidden=final_hidden",
                ),
            )
            and _ordered(
                generation_source,
                (
                    "_select_greedy_token(",
                    "state.final_hidden",
                    "self.lm_head_weight",
                    "self.assets.create_request(",
                ),
            )
            and "np.matmul(terminal, embedding.T)" in selector_source
            and "np.argmax(logits[0])" in selector_source
            and 'self._layer_norm("transformer.ln_f", rows)' in final_ln_source
            and "return self.token_embedding" in lm_head_property_source
        )
    except BaseException:
        exact = False
    if not exact:
        _fail()
    inventory = InitialSelectionNumericInventory(
        schema=SCHEMA,
        status=STATUS,
        purpose=PURPOSE,
        selection_index=0,
        prompt_length=PROMPT_LENGTH,
        generation_input="IMPORTED_POST_LN_F_FINAL_HIDDEN",
        imported_final_hidden_semantics=(
            "LAST_PROMPT_ROW_AFTER_COMPLETE_12_LAYER_PREFILL_AND_LN_F"
        ),
        generation_reapplies_ln_f=False,
        selection_operation="FP32_FINAL_HIDDEN_X_TIED_WTE_TRANSPOSE_THEN_ARGMAX",
        lm_head_weight_ownership="EXACT_HOST_TOKEN_EMBEDDING_OBJECT",
        logits_ownership_now="HOST_NUMPY_MATMUL",
        current_route_is_complete_board_e2e=False,
        full_prefill_provenance_required=True,
        coordinates=canonical_coordinates(),
        layer_coordinate_count=LAYER_COORDINATE_COUNT,
        selection_coordinate_count=SELECTION_COORDINATE_COUNT,
        total_coordinate_count=TOTAL_COORDINATE_COUNT,
        layer_packet_bytes=LAYER_PACKET_BYTES,
        selection_packet_bytes=SELECTION_PACKET_BYTES,
        total_capture_bytes=TOTAL_CAPTURE_BYTES,
        additional_materialization_budget=ADDITIONAL_MATERIALIZATION_BUDGET,
        target_total_materializations=TARGET_TOTAL_MATERIALIZATIONS,
        reference_oracle=(
            "BOARD_FREE_Q8_PREFIX_A_B_C_LN_F_PLUS_FP32_TIED_WTE_LOGITS"
        ),
        board_capture_seam=(
            "SAME_SESSION_PREFIX_TERMINAL_ROW_SLAB_PLUS_LN_F_LOGITS_PACKET"
        ),
        formal_merge_target="I121_540_PLUS_I122_38_EQUALS_FULL16_578",
        board_run_authorized=False,
    )
    if validate_inventory(inventory) is not True:
        _fail()
    return inventory


def validate_inventory(value: object) -> bool:
    try:
        coordinates = canonical_coordinates()
        return bool(
            type(value) is InitialSelectionNumericInventory
            and value.schema == SCHEMA
            and value.status == STATUS
            and value.purpose == PURPOSE
            and value.selection_index == 0
            and value.prompt_length == PROMPT_LENGTH
            and value.generation_input == "IMPORTED_POST_LN_F_FINAL_HIDDEN"
            and value.imported_final_hidden_semantics
            == "LAST_PROMPT_ROW_AFTER_COMPLETE_12_LAYER_PREFILL_AND_LN_F"
            and value.generation_reapplies_ln_f is False
            and value.selection_operation
            == "FP32_FINAL_HIDDEN_X_TIED_WTE_TRANSPOSE_THEN_ARGMAX"
            and value.lm_head_weight_ownership
            == "EXACT_HOST_TOKEN_EMBEDDING_OBJECT"
            and value.logits_ownership_now == "HOST_NUMPY_MATMUL"
            and value.current_route_is_complete_board_e2e is False
            and value.full_prefill_provenance_required is True
            and value.coordinates == coordinates
            and value.layer_coordinate_count == 36
            and value.selection_coordinate_count == 2
            and value.total_coordinate_count == 38
            and value.layer_packet_bytes == 110_592
            and value.selection_packet_bytes == 204_100
            and value.total_capture_bytes == 314_692
            and value.additional_materialization_budget == 2
            and value.target_total_materializations == 32
            and value.formal_merge_target
            == "I121_540_PLUS_I122_38_EQUALS_FULL16_578"
            and value.board_run_authorized is False
            and all(
                type(item) is InitialSelectionCoordinate
                and item.ordinal == index
                and item.selection_index == 0
                and item.byte_count == item.shape[1] * ELEMENT_BYTES
                for index, item in enumerate(value.coordinates)
            )
        )
    except BaseException:
        return False
