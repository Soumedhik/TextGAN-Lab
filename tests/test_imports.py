"""Basic smoke tests for the textgan_lab package."""

import importlib

import pytest

MODULES = [
    "textgan_lab",
    "textgan_lab.learning_rate",
    "textgan_lab.feedback",
    "textgan_lab.checkpointing",
    "textgan_lab.mauve",
    "textgan_lab.diversity",
    "textgan_lab.relgan",
    "textgan_lab.semi_supervised",
    "textgan_lab.wgan",
]


@pytest.mark.parametrize("module_name", MODULES)
def test_modules_import(module_name):
    assert importlib.import_module(module_name)
