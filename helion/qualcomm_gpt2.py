"""Public application entry for Qualcomm-resident GPT-2 text generation.

The heavy model, tokenizer, and Qualcomm backend imports remain lazy.  Importing
this module is therefore safe for application configuration and CLI discovery;
the certified local-snapshot bootstrap is loaded only when the factory is
called.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING
from typing import Final

if TYPE_CHECKING:
    from helion._compiler.qualcomm.resident_gpt2_api import ResidentGPT2TextEngine


QUALCOMM_GPT2_APPLICATION_API_CONTRACT_ID: Final = (
    "helion.qualcomm.gpt2_application_api.v1"
)


def create_resident_gpt2_text_engine_from_local_snapshot(
    snapshot_directory: str | Path,
) -> ResidentGPT2TextEngine:
    """Create the certified default-owned engine from an authenticated snapshot.

    This public application boundary deliberately has no runner-injection
    parameter.  It always forwards to the certified production bootstrap with
    the runner omitted, so the returned engine owns its default Qualcomm runner
    and closes that transport when the engine is closed.
    """

    from helion._compiler.qualcomm.resident_gpt2_bootstrap import (
        create_resident_gpt2_text_engine_from_local_snapshot as bootstrap,
    )

    return bootstrap(snapshot_directory)


__all__ = [
    "QUALCOMM_GPT2_APPLICATION_API_CONTRACT_ID",
    "create_resident_gpt2_text_engine_from_local_snapshot",
]

