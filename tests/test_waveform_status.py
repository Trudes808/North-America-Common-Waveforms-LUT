"""docs/WAVEFORM_STATUS.md and the "built" marks of docs/US_WAVEFORM_MAP.md are what tools/waveform_status.py makes of this tree."""
from __future__ import annotations

import re
from collections import Counter

import pytest

from nacw.core import registry
from tools import waveform_status as ws


@pytest.fixture(scope="module")
def ids():
    return sorted({w for s in ("verify", "demod", "synth") for w in registry.available(s)})


def test_the_documents_are_current(capsys):
    assert ws.main(["--check"]) == 0, capsys.readouterr().out


def test_every_id_has_one_row(ids):
    table = ws.read(ws.STATUS).split("## Waveforms", 1)[1].split("## Labels", 1)[0]
    assert Counter(re.findall(r"^\| `([a-z0-9_]+)` \|", table, re.M)) == Counter(ids)


def test_every_id_is_marked_in_the_map(ids):
    marked = {w for m in ws.MARK.findall(ws.read(ws.MAP)) for w in re.findall(r"`([a-z0-9_]+)`", m)}
    assert marked == set(ids) - set(ws.NO_MAP_ROW)


def test_every_record_label_is_listed():
    table = ws.read(ws.STATUS).split("## Labels", 1)[1]
    assert Counter(re.findall(r"^\| `([^`]+)`", table, re.M)) == Counter({e["label"] for e in ws.load_library()["entries"]} | {"WiFi_OFDM_5MHz"})     # and a record's own text for one of its waveforms


def test_a_stale_document_is_noticed(tmp_path, monkeypatch, capsys):
    old = tmp_path / "docs" / "WAVEFORM_STATUS.md"
    old.parent.mkdir()
    old.write_bytes(ws.STATUS.read_bytes().replace(b"confirmed", b"Confirmed", 1))
    copy = tmp_path / "docs" / "US_WAVEFORM_MAP.md"
    copy.write_bytes(ws.MAP.read_bytes())
    monkeypatch.setattr(ws, "ROOT", tmp_path)
    monkeypatch.setattr(ws, "STATUS", old)
    monkeypatch.setattr(ws, "MAP", copy)
    before = old.read_bytes()
    assert ws.main(["--check"]) == 1 and "WAVEFORM_STATUS.md is stale" in capsys.readouterr().out
    assert old.read_bytes() == before                      # --check writes nothing
    assert ws.main([]) == 0 and ws.main(["--check"]) == 0
