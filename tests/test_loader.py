"""
tests/test_loader.py — Unit tests for dataset parsing and splitting.
"""

import tempfile
import shutil
from pathlib import Path
import numpy as np
import pytest
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.loader import (
    load_all_datasets,
    load_ravdess,
    load_cremad,
    get_class_weights,
    train_val_test_split,
    UNIFIED_LABEL_MAP,
)


# ─────────────── Fixtures: synthetic audio file trees ───────────────

@pytest.fixture
def ravdess_dir(tmp_path):
    """Create a minimal fake RAVDESS directory with properly-named files."""
    audio_dir = tmp_path / "RAVDESS"
    audio_dir.mkdir()
    # Format: modality-vocal_channel-emotion-intensity-statement-repetition-actor.wav
    files = [
        "03-01-01-01-01-01-01.wav",  # neutral, actor 1 (male)
        "03-01-03-01-01-01-02.wav",  # happy,   actor 2 (female)
        "03-01-04-01-01-01-03.wav",  # sad,     actor 3 (male)
        "03-01-05-01-01-01-04.wav",  # angry,   actor 4 (female)
        "03-01-06-01-01-01-05.wav",  # fearful, actor 5 (male)
    ]
    for f in files:
        (audio_dir / f).write_bytes(b"RIFF")  # Minimal stub — just needs to exist
    return str(audio_dir)


@pytest.fixture
def cremad_dir(tmp_path):
    """Create a minimal fake CREMA-D directory with properly-named files."""
    audio_dir = tmp_path / "CREMA-D"
    audio_dir.mkdir()
    files = [
        "1001_DFA_NEU_XX.wav",   # neutral
        "1002_IEO_HAP_HI.wav",   # happy
        "1003_IOM_SAD_LO.wav",   # sad
        "1041_IOM_ANG_MD.wav",   # angry,  actor > 1040 → female
        "1005_DFA_FEA_XX.wav",   # fearful
    ]
    for f in files:
        (audio_dir / f).write_bytes(b"RIFF")
    return str(audio_dir)


# ─────────────── RAVDESS parser ───────────────

class TestLoadRAVDESS:
    def test_correct_row_count(self, ravdess_dir):
        df = load_ravdess(ravdess_dir)
        assert len(df) == 5

    def test_expected_columns(self, ravdess_dir):
        df = load_ravdess(ravdess_dir)
        for col in ("path", "emotion", "emotion_id", "speaker_id", "dataset", "intensity", "gender"):
            assert col in df.columns

    def test_dataset_label(self, ravdess_dir):
        df = load_ravdess(ravdess_dir)
        assert (df["dataset"] == "RAVDESS").all()

    def test_gender_inferred(self, ravdess_dir):
        df = load_ravdess(ravdess_dir)
        # Actor 1 → odd → male
        male = df[df["speaker_id"] == "ravdess_01"]
        assert male["gender"].values[0] == "male"
        # Actor 2 → even → female
        female = df[df["speaker_id"] == "ravdess_02"]
        assert female["gender"].values[0] == "female"

    def test_emotion_ids_valid(self, ravdess_dir):
        df = load_ravdess(ravdess_dir)
        assert (df["emotion_id"] >= 0).all()

    def test_empty_directory(self, tmp_path):
        empty = str(tmp_path / "empty")
        Path(empty).mkdir()
        df = load_ravdess(empty)
        assert len(df) == 0

    def test_ignores_non_ravdess_files(self, tmp_path):
        d = tmp_path / "mixed"
        d.mkdir()
        (d / "random_file.wav").write_bytes(b"x")
        (d / "03-01-03-01-01-01-01.wav").write_bytes(b"x")
        df = load_ravdess(str(d))
        assert len(df) == 1


# ─────────────── CREMA-D parser ───────────────

class TestLoadCREMAD:
    def test_correct_row_count(self, cremad_dir):
        df = load_cremad(cremad_dir)
        assert len(df) == 5

    def test_dataset_label(self, cremad_dir):
        df = load_cremad(cremad_dir)
        assert (df["dataset"] == "CREMA-D").all()

    def test_gender_inferred(self, cremad_dir):
        df = load_cremad(cremad_dir)
        # Actor 1041 > 1040 → female
        female = df[df["speaker_id"] == "cremad_1041"]
        assert female["gender"].values[0] == "female"

    def test_emotion_ids_valid(self, cremad_dir):
        df = load_cremad(cremad_dir)
        assert (df["emotion_id"] >= 0).all()


# ─────────────── Label map ───────────────

class TestUnifiedLabelMap:
    def test_all_emotions_present(self):
        expected = {"neutral", "happy", "sad", "angry", "fearful", "disgust", "calm", "surprised"}
        assert set(UNIFIED_LABEL_MAP.keys()) == expected

    def test_ids_are_unique(self):
        ids = list(UNIFIED_LABEL_MAP.values())
        assert len(ids) == len(set(ids))

    def test_ids_start_at_zero(self):
        assert min(UNIFIED_LABEL_MAP.values()) == 0


# ─────────────── Class weights ───────────────

class TestGetClassWeights:
    def test_returns_array(self, ravdess_dir):
        import pandas as pd
        df = load_ravdess(ravdess_dir)
        weights = get_class_weights(df)
        assert isinstance(weights, np.ndarray)
        assert len(weights) == df["emotion_id"].nunique()

    def test_minority_class_has_higher_weight(self):
        import pandas as pd
        # Create an imbalanced DataFrame
        df = pd.DataFrame({
            "emotion_id": [0] * 90 + [1] * 10,   # Class 0 = majority
        })
        weights = get_class_weights(df)
        assert weights[1] > weights[0]


def test_explicit_dataset_directories(ravdess_dir, cremad_dir):
    for rav, crema, expected in [
        (ravdess_dir, None, {"RAVDESS": 5}),
        (None, cremad_dir, {"CREMA-D": 5}),
        (ravdess_dir, cremad_dir, {"RAVDESS": 5, "CREMA-D": 5}),
    ]:
        df = load_all_datasets(rav, crema)
        assert df.dataset.value_counts().to_dict() == expected
        assert df.path.is_unique


def test_cremad_fallback_only_without_explicit_directory(ravdess_dir, cremad_dir):
    extra = Path(ravdess_dir) / "1009_DFA_ANG_XX.wav"
    extra.touch()
    assert str(extra) in set(load_all_datasets(ravdess_dir).path)
    assert str(extra) not in set(load_all_datasets(ravdess_dir, cremad_dir).path)
    assert len(load_all_datasets(ravdess_dir, ravdess_dir)) == 6


def test_no_dataset_directory():
    with pytest.raises(ValueError, match="director"):
        load_all_datasets()


# ─────────────── Train/val/test split ───────────────

class TestTrainValTestSplit:
    @pytest.fixture
    def combined_df(self, ravdess_dir, cremad_dir):
        import pandas as pd
        df_r = load_ravdess(ravdess_dir)
        df_c = load_cremad(cremad_dir)
        return pd.concat([df_r, df_c], ignore_index=True)

    def test_sizes_sum_to_total(self, combined_df):
        train, val, test = train_val_test_split(
            combined_df, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15,
            speaker_independent=True,
        )
        assert len(train) + len(val) + len(test) == len(combined_df)

    def test_speaker_independence(self, combined_df):
        train, val, test = train_val_test_split(
            combined_df, speaker_independent=True
        )
        train_spk = set(train["speaker_id"])
        val_spk = set(val["speaker_id"])
        test_spk = set(test["speaker_id"])
        # No speaker should appear in more than one split
        assert len(train_spk & val_spk) == 0
        assert len(train_spk & test_spk) == 0
        assert len(val_spk & test_spk) == 0

    def test_non_speaker_independent(self):
        import pandas as pd

        # Each class can be divided exactly at both stratification steps.
        # Unequal frequencies distinguish stratification from equal balancing.
        counts = np.array([40, 20, 20, 10, 10])
        df = pd.DataFrame({
            "path": [f"{i}.wav" for i in range(counts.sum())],
            "emotion_id": np.repeat(np.arange(len(counts)), counts),
        })
        train, val, test = train_val_test_split(
            df, train_ratio=0.5, val_ratio=0.3, test_ratio=0.2,
            speaker_independent=False,
        )

        for split, tenths in ((train, 5), (val, 3), (test, 2)):
            np.testing.assert_array_equal(
                np.bincount(split["emotion_id"]), counts * tenths // 10
            )
        paths = pd.concat([train, val, test])["path"]
        assert sorted(paths) == sorted(df["path"])

    def test_rejects_too_small_stratified_holdout(self, combined_df):
        # The default holdout has only four slots for five emotions.
        with pytest.raises(ValueError):
            train_val_test_split(combined_df, speaker_independent=False)

    def test_deterministic(self, combined_df):
        t1, v1, te1 = train_val_test_split(combined_df, random_state=42)
        t2, v2, te2 = train_val_test_split(combined_df, random_state=42)
        assert list(t1["path"]) == list(t2["path"])


@pytest.mark.parametrize("count", [1, 2])
def test_split_requires_enough_speakers(count):
    import pandas as pd
    df = pd.DataFrame({"speaker_id": range(count), "emotion_id": 1})
    with pytest.raises(ValueError, match=rf"{count} speaker"):
        train_val_test_split(df)


@pytest.mark.parametrize("ratios", [(1.2, -0.1, -0.1), (0.5, 0.2, 0.1), (np.nan, 0, 1)])
def test_invalid_ratios(ratios):
    import pandas as pd
    with pytest.raises(ValueError, match="ratio"):
        train_val_test_split(pd.DataFrame(), *ratios)


@pytest.mark.parametrize("count, ratios, sizes", [
    (3, (0.7, 0.15, 0.15), [1, 1, 1]),
    (3, (0.05, 0.9, 0.05), [1, 1, 1]),
    (2, (0.8, 0, 0.2), [1, 0, 1]),
    (1, (1, 0, 0), [1, 0, 0]),
    (4, (0, 0.5, 0.5), [0, 2, 2]),
    (20, (0.7, 0.15, 0.15), [14, 3, 3]),
])
def test_speaker_allocations(count, ratios, sizes):
    import pandas as pd
    df = pd.DataFrame({"speaker_id": np.repeat(np.arange(count), 2), "emotion_id": 1})
    parts = train_val_test_split(df, *ratios)
    assert [part.speaker_id.nunique() for part in parts] == sizes
    assert sorted(pd.concat(parts).speaker_id) == sorted(df.speaker_id)
