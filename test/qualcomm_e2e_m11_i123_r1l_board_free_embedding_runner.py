"""I123 board-free destination runner with independent embedding row-add."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from test import qualcomm_e2e_m2_reference_runner as reference
from test.qualcomm_e2e_m11_i122_r1k_board_free_destination_reference_runner import (
    BoardFreeDestinationReferenceRunner,
)


@dataclass
class BoardFreeEmbeddingArena:
    token_table: np.ndarray
    position_table: np.ndarray
    token_arena: object
    position_arena: object

    @property
    def released(self) -> bool:
        return bool(self.token_arena.released and self.position_arena.released)

    def release(self) -> None:
        first: BaseException | None = None
        for arena in (self.position_arena, self.token_arena):
            try:
                arena.release()
            except BaseException as error:
                if first is None:
                    first = error
        if first is not None:
            raise first


class BoardFreeI123EmbeddingRunner(BoardFreeDestinationReferenceRunner):
    """Host oracle only; never presents its arithmetic as a board verdict."""

    def __init__(
        self, *, fail_embedding_at: int | None = None, **failures: object
    ) -> None:
        super().__init__(**failures)
        self.fail_embedding_at = fail_embedding_at
        self.embedding_lookup_count = 0
        self.host_hidden_ingress_count = 0
        self.embedding_requests: list[tuple[int, int]] = []

    def resident_embedding_arena(
        self, token_embedding: np.ndarray, position_embedding: np.ndarray
    ) -> BoardFreeEmbeddingArena:
        self._staging_calls.extend((
            ("token_embedding", token_embedding.nbytes),
            ("position_embedding", position_embedding.nbytes),
        ))
        self._stage_failure("embeddings")
        return BoardFreeEmbeddingArena(
            token_embedding,
            position_embedding,
            self._arena("token_embedding", 0),
            self._arena("position_embedding", 0),
        )

    def resident_embedding_lookup_add(
        self,
        arena: BoardFreeEmbeddingArena,
        token_id: int,
        position: int,
    ) -> reference._ReferenceTensor:
        if arena.released:
            raise ValueError("released board-free embedding arena")
        if type(token_id) is not int or not 0 <= token_id < 50257:
            raise ValueError("invalid board-free token_id")
        if type(position) is not int or not 0 <= position < 1024:
            raise ValueError("invalid board-free position")
        if self.embedding_lookup_count + 1 == self.fail_embedding_at:
            raise RuntimeError("injected board-free embedding invoke failure")
        self._numeric("embedding_lookup_add")
        self.embedding_lookup_count += 1
        self.embedding_requests.append((token_id, position))
        # Independent numpy oracle: explicit fp32 add of the two selected rows.
        hidden = np.add(
            arena.token_table[token_id],
            arena.position_table[position],
            dtype=np.float32,
        ).reshape(1, 768)
        return reference._ReferenceTensor(self, "embedding_lookup_add", hidden)

    def resident_fp32_from_host(
        self, hidden: np.ndarray
    ) -> reference._ReferenceTensor:
        self.host_hidden_ingress_count += 1
        return super().resident_fp32_from_host(hidden)
