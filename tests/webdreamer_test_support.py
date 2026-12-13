"""Load the real modules without initializing optional provider SDKs."""

import importlib.util
import os
from pathlib import Path
import sys
import types
from unittest.mock import patch


def load_scoring():
    for dependency in ["numpy", "PIL.Image", "tqdm"]:
        importlib.import_module(dependency)
    openai = types.ModuleType("openai")
    openai.OpenAI = lambda **kwargs: object()
    world_model = types.ModuleType("world_model")
    world_model.WebWorldModel = object
    path = Path(__file__).resolve().parents[1] / "simulation_scoring.py"
    spec = importlib.util.spec_from_file_location("test_simulation_scoring", path)
    module = importlib.util.module_from_spec(spec)
    with (
        patch.dict(sys.modules, {"openai": openai, "world_model": world_model}),
        patch.dict(os.environ, {"OPENAI_API_KEY": "offline-test-placeholder"}),
    ):
        spec.loader.exec_module(module)
    return module


def load_world_model():
    openai = types.ModuleType("openai")
    openai.OpenAI = object
    anthropic = types.ModuleType("anthropic")
    anthropic.Anthropic = type("Anthropic", (), {})
    utils = types.ModuleType("llms.utils")
    utils.openai_messages_to_claude = lambda messages: (messages, "")
    path = Path(__file__).resolve().parents[1] / "world_model.py"
    spec = importlib.util.spec_from_file_location("test_world_model", path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(
        sys.modules, {"openai": openai, "anthropic": anthropic, "llms.utils": utils}
    ):
        spec.loader.exec_module(module)
    return module
