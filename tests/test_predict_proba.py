"""Testy predict_with_proba (sklearn i AutoGluon)."""

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from asi_project.model_package import positive_class_proba, predict_with_proba

ROWS = pd.DataFrame({"num": [1.0, 2.0, 3.0], "extra": ["a", "b", "c"]})


class AutoGluonLikeModel:
    def __init__(self, columns=(0, 1)):
        self.columns = list(columns)

    def predict(self, X):
        return pd.Series([1, 0, 1], index=X.index)

    def predict_proba(self, X):
        return pd.DataFrame([[0.2, 0.8], [0.9, 0.1], [0.4, 0.6]], columns=self.columns)


def test_sklearn_format_returns_positive_class_column() -> None:
    model = DummyClassifier(strategy="prior").fit(ROWS[["num"]], [0, 1, 0])

    labels, proba = predict_with_proba(model, ROWS, ["num"])

    assert labels.tolist() == [0, 0, 0]
    assert proba == pytest.approx([1 / 3] * 3)


def test_autogluon_format_returns_positive_class_column() -> None:
    labels, proba = predict_with_proba(AutoGluonLikeModel(), ROWS, ["num"])

    assert labels.tolist() == [1, 0, 1]
    assert proba == pytest.approx([0.8, 0.1, 0.6])


def test_positive_column_is_found_by_name_not_position() -> None:
    proba = positive_class_proba(AutoGluonLikeModel(columns=(1, 0)), ROWS[["num"]])

    assert proba == pytest.approx([0.2, 0.9, 0.4])


def test_missing_positive_class_is_an_error() -> None:
    with pytest.raises(ValueError, match="klasy pozytywnej"):
        positive_class_proba(AutoGluonLikeModel(columns=("no", "yes")), ROWS[["num"]])


def test_missing_feature_is_an_error() -> None:
    with pytest.raises(ValueError, match="Brak wymaganych cech"):
        predict_with_proba(AutoGluonLikeModel(), ROWS, ["num", "other"])


def test_labels_are_numpy_array() -> None:
    labels, _proba = predict_with_proba(AutoGluonLikeModel(), ROWS, ["num"])

    assert isinstance(labels, np.ndarray)
