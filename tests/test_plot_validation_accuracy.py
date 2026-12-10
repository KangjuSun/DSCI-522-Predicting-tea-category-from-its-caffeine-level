import altair as alt
import pandas as pd
import pytest

from src.plot_validation_accuracy import plot_validation_accuracy


def test_two_models():
    data = pd.DataFrame({"CV Score": [0.5, 0.8]}, index=["Dummy", "Tree"])
    chart = plot_validation_accuracy(data)
    assert isinstance(chart, alt.Chart)
    assert len(chart.data) == 2


def test_three_models():
    data = pd.DataFrame(
        {"CV Score": [0.3, 0.6, 0.9]}, index=["A", "B", "C"]
    )
    chart = plot_validation_accuracy(data)
    assert chart.data["index"].tolist() == ["A", "B", "C"]


def test_empty_data():
    data = pd.DataFrame({"CV Score": []})
    with pytest.raises(ValueError, match="Input cannot be empty"):
        plot_validation_accuracy(data)


def test_missing_column():
    data = pd.DataFrame({"Accuracy": [0.8]})
    with pytest.raises(ValueError, match="Missing CV Score column"):
        plot_validation_accuracy(data)
