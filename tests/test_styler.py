"""Tests for C2 — VoiceStyler (likeness-gated prompted styler + fine-tune scaffold).

Offline: a stub generator + a controllable fake likeness model exercise the gating
logic; export_finetune_data is tested with MockGenerator + injected passages.
"""
import json
import sys
import pathlib

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from cce.styler import VoiceStyler, export_finetune_data
from cce.adapters.generator_mock import MockGenerator


class _StubGen:
    def __init__(self, out):
        self._out = out

    def generate(self, system, messages, **kw):
        return self._out


class _FakeLM:
    def __init__(self, mapping):
        self._m = mapping

    def predict_likeness(self, t):
        return self._m.get(t, 0.5)


def test_restyle_returns_rewrite():
    s = VoiceStyler(_StubGen("VOICED"))
    assert s.restyle("some text") == "VOICED"


def test_restyle_gated_keeps_better_rewrite():
    s = VoiceStyler(_StubGen("REWRITTEN"), likeness_model=_FakeLM({"ORIGINAL": 0.4, "REWRITTEN": 0.8}))
    res = s.restyle_gated("ORIGINAL")
    assert res["gated"] is True
    assert res["improved"] is True
    assert res["text"] == "REWRITTEN"


def test_restyle_gated_keeps_original_when_worse():
    s = VoiceStyler(_StubGen("REWRITTEN"), likeness_model=_FakeLM({"ORIGINAL": 0.9, "REWRITTEN": 0.3}))
    res = s.restyle_gated("ORIGINAL")
    assert res["improved"] is False
    assert res["text"] == "ORIGINAL"  # voice can only go up, never down


def test_restyle_gated_ungated_without_model():
    s = VoiceStyler(_StubGen("REWRITTEN"), likeness_model=None)
    res = s.restyle_gated("ORIGINAL")
    assert res["gated"] is False
    assert res["text"] == "REWRITTEN"


def test_export_finetune_data_writes_generic_to_real_pairs(tmp_path):
    out = tmp_path / "styler.jsonl"
    passages = [
        "A venture arm earns its seat by spotting the parent's next market a year before the strategy team does.",
        "Strategic value is the all-weather case for corporate venture capital.",
    ]
    n = export_finetune_data(MockGenerator(), str(out), passages=passages, n=2)
    assert n >= 1
    rows = [json.loads(line) for line in open(out, encoding="utf-8")]
    assert all({"instruction", "input", "output"} <= set(r) for r in rows)
    # The 'output' (target) is always the REAL passage — never synthesized.
    assert any(r["output"] in passages for r in rows)
