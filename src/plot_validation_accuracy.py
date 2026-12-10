import altair as alt
import pandas as pd


def plot_validation_accuracy(result):
    """Create a bar chart of model validation accuracy.

    Parameters
    ----------
    result : pandas.DataFrame
        Model scores with a 'CV Score' column.

    Returns
    -------
    alt.Chart
        Bar chart comparing the models.
    """
    if not isinstance(result, pd.DataFrame):
        raise TypeError("Input must be a DataFrame")

    if "CV Score" not in result.columns:
        raise ValueError("Missing CV Score column")

    if result.empty:
        raise ValueError("Input cannot be empty")

    return alt.Chart(
        result.reset_index(), width=300, height=120
    ).mark_bar().encode(
        y=alt.Y("index:N", sort="x", title="Model"),
        x=alt.X("CV Score:Q", axis=alt.Axis(format=".0%"))
    )
