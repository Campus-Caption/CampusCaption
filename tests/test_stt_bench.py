"""The model test bench: scoring rules and report (no real model needed)."""
import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("stt_bench", Path(__file__).parent.parent / "scripts" / "stt_bench.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def test_norm_matches_first_live_test_rules():
    assert bench.norm("Um 23:59 Uhr, also 72,5 %!") == ["um", "23.59", "uhr", "also", "72,5", "prozent"]
    assert bench.norm("Softmax-Funktion.") == ["softmaxfunktion"]
    assert bench.norm("Raum J1.08") == bench.norm("Raum J 1.08")


def test_align_counts_and_lists_errors():
    S, D, I, ops = bench.align("wir lernen heute viel".split(), "wir lernen hohc viel mehr".split())
    assert (S, D, I) == (1, 0, 1)
    assert ops == ["heute → hohc", "(extra) → mehr"]


def test_silence_gives_no_pieces():
    assert bench.cut_pieces(np.zeros(16000 * 3, dtype=np.float32)) == []


def test_report_flags_errors_all_models_share(tmp_path):
    f = {"wer": 10.0, "S": 1, "D": 0, "I": 0, "words": 10, "compute_s": 1.0, "audio_s": 10.0, "text": "x"}
    res = {
        "a": {"wer": 10.0, "rtf": 0.1, "piece_max_s": 0.2, "gpu_mb": 900, "files": {"t": {**f, "errors": ["noch → hohc"]}}},
        "b": {"wer": 20.0, "rtf": 0.2, "piece_max_s": 0.3, "gpu_mb": None,
              "files": {"t": {**f, "wer": 20.0, "errors": ["noch → hohc", "so → zu"]}}},
        "c": {"error": "load failed: x"},
    }
    bench.write_report(tmp_path, res, {"t": (10.0, [])})
    md = (tmp_path / "results.md").read_text(encoding="utf-8")
    assert "- **t:** noch → hohc" in md
    assert md.index("| a |") < md.index("| b |")  # best first
    assert "load failed" in md
