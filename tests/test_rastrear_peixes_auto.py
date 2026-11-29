import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from rastrear_peixes_auto import (
    PALETTE_BGR,
    SUMMARY_COLUMNS,
    _color_for_id,
    summarize_trajectories,
)


def _row(frame, tempo_s, track_id, confianca=0.9, largura_px=10, classe_prompt="fish"):
    """One trajectory row, shaped exactly like the rows run_tracking appends."""
    return {
        "frame": frame,
        "tempo_s": tempo_s,
        "track_id": track_id,
        "x1": 0,
        "y1": 0,
        "x2": largura_px,
        "y2": 10,
        "cx": largura_px // 2,
        "cy": 5,
        "largura_px": largura_px,
        "altura_px": 10,
        "confianca": confianca,
        "classe_prompt": classe_prompt,
    }


def test_summarize_trajectories_multi_fish_rows():
    rows = [
        _row(0, 0.0, 1, confianca=0.9, largura_px=10, classe_prompt="tuna"),
        _row(1, 0.04, 1, confianca=0.8, largura_px=12, classe_prompt="fish"),
        _row(2, 0.08, 1, confianca=0.7, largura_px=14, classe_prompt="tuna"),
        _row(0, 0.0, 2, confianca=0.6, largura_px=20, classe_prompt="shark"),
        _row(1, 0.04, 2, confianca=0.5, largura_px=22, classe_prompt="shark"),
    ]
    resumo = summarize_trajectories(rows)

    # Sorted by frames_visiveis descending: track 1 (3 frames) before track 2 (2).
    assert list(resumo["track_id"]) == [1, 2]

    by_id = resumo.set_index("track_id")
    assert by_id.loc[1, "frames_visiveis"] == 3
    assert by_id.loc[2, "frames_visiveis"] == 2
    assert by_id.loc[1, "primeiro_segundo"] == 0.0
    assert by_id.loc[1, "ultimo_segundo"] == 0.08
    assert by_id.loc[1, "duracao_em_cena_s"] == 0.08
    assert by_id.loc[1, "confianca_media"] == pytest.approx(0.8)
    assert by_id.loc[1, "largura_media_px"] == pytest.approx(12.0)
    assert by_id.loc[2, "confianca_media"] == pytest.approx(0.55)
    assert by_id.loc[2, "largura_media_px"] == pytest.approx(21.0)
    # Most frequent predicted class per track.
    assert by_id.loc[1, "classe_prevista"] == "tuna"
    assert by_id.loc[2, "classe_prevista"] == "shark"


def test_summarize_trajectories_empty_list_returns_empty_frame_with_columns():
    resumo = summarize_trajectories([])

    assert resumo.empty
    assert list(resumo.columns) == SUMMARY_COLUMNS


def test_color_for_id_cycles_through_palette():
    assert _color_for_id(0) == PALETTE_BGR[0]
    assert _color_for_id(len(PALETTE_BGR)) == PALETTE_BGR[0]
    assert _color_for_id(len(PALETTE_BGR) + 1) == PALETTE_BGR[1]
