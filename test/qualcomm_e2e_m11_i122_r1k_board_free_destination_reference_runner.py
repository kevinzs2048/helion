"""I122-owned board-free runner with diagnostic destination semantics.

The numerical kernels remain the accepted host Q8 reference oracles.  This
extension models the production diagnostic slab/destination ownership surface
used by the same-request hybrid route without opening a device or session.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final

import numpy as np

from test import qualcomm_e2e_m2_reference_runner as reference


DIAGNOSTIC_ROWS: Final = 36
HIDDEN_ELEMENTS: Final = 768
TAPS: Final = ("A", "B", "C")


class BoardFreeDestinationReferenceError(RuntimeError):
    """The board-free destination protocol or injected lifecycle failed."""


@dataclass(slots=True)
class BoardFreeDiagnosticSlab:
    array: np.ndarray
    next_step: int = 0
    active_step: int | None = None
    cursor: int = 0
    live_views: int = 0
    released: bool = False


class _BoardFreeDestination(reference._ReferenceTensor):
    def __init__(
        self,
        runner: BoardFreeDestinationReferenceRunner,
        slab: BoardFreeDiagnosticSlab,
        index: int,
        layer: int,
        tap: str,
    ) -> None:
        super().__init__(
            runner,
            "diagnostic_destination",
            slab.array[index : index + 1],
        )
        self.array = slab.array[index : index + 1]
        self.slab = slab
        self.layer = layer
        self.tap = tap
        slab.live_views += 1

    def release(self) -> None:
        super().release()
        self.slab.live_views -= 1


class BoardFreeDestinationReferenceRunner(reference.BoardFreeQ8ReferenceRunner):
    """Authentic host-oracle runner for the same-request destination route."""

    def __init__(
        self,
        *,
        fail_coordinate: tuple[int, int, str] | None = None,
        fail_materialize: bool = False,
        fail_release_once: bool = False,
        **reference_failures: Any,
    ) -> None:
        super().__init__(**reference_failures)
        self.fail_coordinate = fail_coordinate
        self.fail_materialize = fail_materialize
        self.fail_release_once = fail_release_once
        self.slab_allocation_count = 0
        self.slab_release_count = 0
        self.diagnostic_materialization_count = 0
        self.copy_mode_count = 0
        self.slabs: list[BoardFreeDiagnosticSlab] = []

    def resident_kv_arena(
        self,
        slabs: int,
        capacity: int,
        row_elems: int,
    ) -> object:
        return super().resident_kv_arena(
            slabs=slabs,
            capacity=capacity,
            row_elems=row_elems,
        )

    def allocate_resident_diagnostic_slab(self) -> BoardFreeDiagnosticSlab:
        slab = BoardFreeDiagnosticSlab(
            np.zeros((DIAGNOSTIC_ROWS, HIDDEN_ELEMENTS), dtype=np.float32)
        )
        self.slabs.append(slab)
        self.slab_allocation_count += 1
        return slab

    def _require_owned_slab(self, slab: object) -> BoardFreeDiagnosticSlab:
        if (
            type(slab) is not BoardFreeDiagnosticSlab
            or not any(slab is candidate for candidate in self.slabs)
            or slab.released
            or type(slab.live_views) is not int
            or slab.live_views < 0
        ):
            raise BoardFreeDestinationReferenceError(
                "invalid or released board-free diagnostic slab"
            )
        return slab

    def begin_resident_diagnostic_step(
        self, slab: BoardFreeDiagnosticSlab, step: int
    ) -> None:
        owned = self._require_owned_slab(slab)
        if (
            owned.live_views != 0
            or owned.active_step is not None
            or type(step) is not int
            or step != owned.next_step
        ):
            raise BoardFreeDestinationReferenceError(
                "invalid board-free diagnostic step transition"
            )
        owned.active_step = step
        owned.cursor = 0

    def reserve_resident_diagnostic_destination(
        self,
        slab: BoardFreeDiagnosticSlab,
        layer: int,
        tap: str,
    ) -> _BoardFreeDestination:
        owned = self._require_owned_slab(slab)
        expected = (owned.cursor // 3, TAPS[owned.cursor % 3])
        if (
            owned.active_step is None
            or owned.cursor >= DIAGNOSTIC_ROWS
            or (layer, tap) != expected
        ):
            raise BoardFreeDestinationReferenceError(
                "invalid board-free diagnostic destination order"
            )
        destination = _BoardFreeDestination(
            self,
            owned,
            owned.cursor,
            layer,
            tap,
        )
        owned.cursor += 1
        return destination

    def _require_destination(
        self,
        destination: object,
        tap: str,
    ) -> _BoardFreeDestination:
        if (
            type(destination) is not _BoardFreeDestination
            or destination._runner is not self
            or destination.released
            or destination.tap != tap
            or destination.slab.active_step is None
        ):
            raise BoardFreeDestinationReferenceError(
                "invalid board-free diagnostic destination"
            )
        coordinate = (
            destination.slab.active_step,
            destination.layer,
            destination.tap,
        )
        if coordinate == self.fail_coordinate:
            raise BoardFreeDestinationReferenceError(
                "injected board-free destination producer failure"
            )
        return destination

    def resident_layernorm(
        self,
        value: Any,
        params: Any,
        *,
        eps: float,
        output_destination: _BoardFreeDestination | None = None,
    ) -> Any:
        destination = (
            None
            if output_destination is None
            else self._require_destination(output_destination, "A")
        )
        produced = super().resident_layernorm(value, params, eps=eps)
        if destination is None:
            return produced
        destination.array[...] = produced.array
        produced.release()
        return destination

    def resident_residual_add(
        self,
        left: Any,
        right: Any,
        *,
        output_destination: _BoardFreeDestination | None = None,
    ) -> Any:
        destination = None
        if output_destination is not None:
            if type(output_destination) is not _BoardFreeDestination:
                raise BoardFreeDestinationReferenceError(
                    "invalid board-free residual destination"
                )
            destination = self._require_destination(
                output_destination, output_destination.tap
            )
            if destination.tap not in ("B", "C"):
                raise BoardFreeDestinationReferenceError(
                    "invalid board-free residual tap"
                )
        produced = super().resident_residual_add(left, right)
        if destination is None:
            return produced
        destination.array[...] = produced.array
        produced.release()
        return destination

    def materialize_resident_diagnostic_step(
        self, slab: BoardFreeDiagnosticSlab
    ) -> bytearray:
        owned = self._require_owned_slab(slab)
        if (
            owned.active_step is None
            or owned.cursor != DIAGNOSTIC_ROWS
            or owned.live_views != 0
        ):
            raise BoardFreeDestinationReferenceError(
                "incomplete board-free diagnostic step"
            )
        if self.fail_materialize:
            self.fail_materialize = False
            raise BoardFreeDestinationReferenceError(
                "injected board-free diagnostic materialization failure"
            )
        payload = bytearray(
            memoryview(owned.array.astype("<f4", copy=False)).cast("B")
        )
        owned.next_step += 1
        owned.active_step = None
        self.diagnostic_materialization_count += 1
        return payload

    def release_resident_diagnostic_slab(
        self, slab: BoardFreeDiagnosticSlab
    ) -> None:
        owned = self._require_owned_slab(slab)
        if owned.live_views != 0:
            raise BoardFreeDestinationReferenceError(
                "board-free diagnostic slab still has live destinations"
            )
        if self.fail_release_once:
            self.fail_release_once = False
            raise BoardFreeDestinationReferenceError(
                "injected board-free diagnostic slab release failure"
            )
        owned.array[...] = np.float32(0.0)
        owned.active_step = None
        owned.cursor = 0
        owned.released = True
        self.slab_release_count += 1
