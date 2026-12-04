"""Train, long: opus-train with a 600 s training cap (killed at 630 s) instead of 300 s."""
import importlib.util
import os

_spec = importlib.util.spec_from_file_location(
    "opus_train_method", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "opus-train", "method.py"))
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)

META = {"tags": ["train"], "llms": ["opus"]}


def run(task, workdir, llm):
    _base.run(task, workdir, llm, cap=600)
