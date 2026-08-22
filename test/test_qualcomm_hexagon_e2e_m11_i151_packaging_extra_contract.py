"""Focused board-free tests for the I151 packaging repair."""

from __future__ import annotations

from pathlib import Path
import tomllib

from test import qualcomm_e2e_m11_i151_packaging_extra_contract as contract


def test_pyproject_has_exact_named_extra_and_unchanged_base_dependencies() -> None:
    project = tomllib.loads(Path("pyproject.toml").read_text())["project"]
    assert tuple(project["dependencies"]) == contract.BASE_REQUIREMENTS
    assert tuple(
        project["optional-dependencies"][contract.EXTRA_NAME]
    ) == contract.EXTRA_REQUIREMENTS
    assert project["scripts"] == {
        "helion-qualcomm-gpt2": "helion.qualcomm_gpt2_cli:main"
    }


def test_documentation_states_plain_and_extra_install_semantics() -> None:
    readme = Path("README.md").read_text()
    assert "pip install 'helion[qualcomm-gpt2]'" in readme
    assert "A plain `pip install helion` does not promise" in readme
    assert "Triton remains a documented Helion prerequisite" in readme


def test_extra_covers_static_production_console_import_chain() -> None:
    model = Path("helion/_compiler/qualcomm/resident_gpt2_model.py").read_text()
    bootstrap = Path(
        "helion/_compiler/qualcomm/resident_gpt2_bootstrap.py"
    ).read_text()
    text = Path("helion/_compiler/qualcomm/resident_gpt2_text.py").read_text()
    assert "import torch\n" in model
    assert 'metadata.version("torchao")' in model
    assert "from torchao.quantization import" in model
    assert "from transformers import GPT2LMHeadModel" in bootstrap
    assert "use_safetensors=True" in bootstrap
    assert "from tokenizers import Tokenizer" in text
