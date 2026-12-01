"""
Read in training data and perform exploratory analysis. 

Generate table with summary statistics for each tea category and a figure showing frequency of each tea 
category by caffeine class. Save table to csv file and figure to png file.
 """
 
from pathlib import Path

import click
import os
import pandas as pd
import altair as alt


# table design
def summary_table(tea_data):
    """
    Summary statistics by tea category for caffeine level, tea body, and oxidation level.
    
    Parameters
    ----------
    tea_data : str
        dataframe containing processed training data from the Chinese tea dataset

    Returns
    -------
    summary_table : pandas dataframe
        summary table with 5 columns

    Examples
    --------
    summary_table(tea_train)

    """
    table = (
            tea_data.groupby("category", as_index=False)
                .agg(
                    count=("category", "size"),
                    most_frequent_caffeine=("caffeine_level", lambda x: x.mode().iloc[0]),
                    most_frequent_body=("body", lambda x: x.mode().iloc[0]),
                    mean_oxidation=("oxidation_level", "mean"),
                )
                .round({"mean_oxidation": 3})
        )
    return table

# figure design
def distribution_plot(tea_data):
    """
    Bivariate distribution plot (circle chart) of frequency of caffeine level and tea category.
    
    Parameters
    ----------
    tea_data : str
        dataframe containing processed training data from the Chinese tea dataset

    Returns
    -------
    chart : altair plot object
        bubble chart of frequency of tea category by caffeine level

    Examples
    --------
    distribution_plot(tea_train)

    """
    caffeine_level_order = ["low", "moderate", "high"]
    chart = (
        alt.Chart(tea_data, width = 120, height = 200)
        .mark_circle()
        .encode(
            x=alt.X(
                "caffeine_level:N",
                title="Caffeine Level",
                sort=caffeine_level_order,
                axis=alt.Axis(labelAngle=0),
            ),
            y=alt.Y("category:N", title="Tea Category"),
            size=alt.Size(
                "count():Q",
                title="Number of Teas",
                scale=alt.Scale(range=[50, 500]),
            ),
            color=alt.Color("category:N", legend=None),
        )
        .properties(
            title="Tea Category Distribution by Caffeine Level",
        )
    )
    return chart

@click.command()
@click.option(
    "--train-data",
    type=click.Path(exists=True, dir_okay=False),
    required=True,
    help="Path to the training data (.csv).",
)
@click.option(
    "--write-table-to",
    type=click.Path(file_okay=False),
    required=True,
    help="Folder to save the table in (created if it doesn't exist).",
)
@click.option(
    "--write-figure-to",
    type=click.Path(file_okay=False),
    required=True,
    help="Folder to save the figure in (created if it doesn't exist).",
)

def main(train_data, write_table_to, write_figure_to):
    """
    Perform exploratory analysis of caffeine level and tea category. Save tables and figures.

    Parameters
    ----------
    train_data : str
        URL of the CSV file to import training data.
    write_table_to : str
        Folder to save the table in, e.g. ``results/tables``. Created if it
        does not exist. The file keeps the name from the end of the URL.
    write_figure_to : str
        Folder to save the figures in, e.g. ``results/figures``. Created if it
        does not exist. The file keeps the name from the end of the URL.

    Returns
    -------
    None
        The table and figures are generated and saved to the ``write_to`` folder.

    Examples
    --------
    From the command line:

    $ python scripts/eda.py --train-data data/processed/tea_train.csv --write-table-to results/tables --write-figure-to results/figures
    """
    tea_train = pd.read_csv(train_data)

    # summary, table 1
    table = summary_table(tea_train)

    write_table_to = Path(write_table_to)
    write_table_to.mkdir(parents=True, exist_ok=True)
    table.to_csv(write_table_to / "eda_summary_table.csv", index=False)

    # distribution plot, figure 1
    chart = distribution_plot(tea_train)

    write_figure_to = Path(write_figure_to)
    os.makedirs(write_figure_to, exist_ok=True)
    chart.save(os.path.join(write_figure_to, "caffeine_by_tea_category.png"), scale_factor=2)


if __name__ == "__main__":
    main()
