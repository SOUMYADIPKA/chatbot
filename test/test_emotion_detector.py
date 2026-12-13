import os

import numpy as np

import emotion_detector as detector


DATASET = os.path.join(detector.PROJECT_DIR, "emotion_training")


def test_ravdess_dataframe_loads_all_speech_files():
    dataframe = detector.load_ravdess_dataframe(DATASET)
    assert len(dataframe) == 1440
    assert set(dataframe["actor"]) == set(range(1, 25))
    assert set(dataframe["emotion"]) == set(detector.EMOTION_LABELS.values())


def test_mel_feature_has_fixed_width():
    dataframe = detector.load_ravdess_dataframe(DATASET)
    feature = detector.extract_mel_spectrogram(dataframe.iloc[0]["path"])
    assert feature.shape == (128,)
    assert np.isfinite(feature).all()


def test_classifier_has_expected_output_classes():
    model = detector.build_classifier(input_width=128, num_classes=8)
    assert model.output_shape == (None, 8)
