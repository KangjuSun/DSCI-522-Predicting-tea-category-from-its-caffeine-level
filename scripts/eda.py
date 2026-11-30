"""
Read in training data and perform exploratory analysis. 

Generate table with summary statistics for each tea category and a figure showing frequency of each tea 
category by caffeine class. 
 """

import click
import os
import pandas as pd
import altair as alt


@click.command()
@click.option(
    "--training-data",
    type=click.Path(exists=True, dir_okay=False),
    required=True,
    help="Path to the training data (.csv).",
)
@click.option(
    "--figure-to",
    type=click.Path(file_okay=False),
    required=True,
    help="Folder to save the figure in (created if it doesn't exist).",
)

# do exploration and write out stuff
def main(train_data):
    train = pd.read_csv(train_data)

    # summary, table 1
    summary_table = (
        train.groupby("category", as_index=False)
            .agg(
                count=("category", "size"),
                most_frequent_caffeine=("caffeine_level", lambda x: x.mode().iloc[0]),
                most_frequent_body=("body", lambda x: x.mode().iloc[0]),
                mean_oxidation=("oxidation_level", "mean"),
            )
            .round({"mean_oxidation": 3})
    )

    pd.write_csv(summary_table)

    # distribution plot, figure 1
    caffeine_level_order = ["low", "moderate", "high"]
    chart = (
        alt.Chart(train, width = 120, height = 200)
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

    os.makedirs(figure_to, exist_ok=True)
    chart.save(os.path.join(figure_to, "caffeine_by_tea_category.png"), scale_factor=2)

if __name__ == "__main__":
    main()
