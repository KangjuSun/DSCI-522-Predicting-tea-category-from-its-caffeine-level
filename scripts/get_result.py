"""Generate model comparison charts and confusion matrices."""

import click
import altair as alt
import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from sklearn.metrics import confusion_matrix


def plot_validation_accuracy(result):
    """Create a bar chart of cross-validation accuracy for each model.

    Parameters
    ----------
    result : pd.DataFrame
        DataFrame containing model names and their corresponding cross-validation scores.

    Returns
    -------
    alt.Chart
        Bar chart comparing validation accuracy across the models.
    """
    chart = alt.Chart(result.reset_index(), width = 300, height = 120).mark_bar().encode(
        y=alt.Y("index:N", sort='x', title="Model"),
        x=alt.X("CV Score:Q", axis=alt.Axis(format=".0%"))
    )
    return chart


def plot_confusion_matrix(tree, X_train, y_train):
    """Create a confusion matrix for the caffeine-only decision tree.

    Parameters
    ----------
    tree : sklearn estimator
        Fitted caffeine-only decision-tree model.
    X_train : pandas.DataFrame
        Training feature data.
    y_train : pandas.Series
        True training target categories.

    Returns
    -------
    pandas.DataFrame
        Confusion matrix with human-readable tea-category labels.
    """
    predictions = tree.predict(X_train)
    labels = np.array([label.removesuffix(' Tea') for label in tree.classes_])

    confus_matrix = pd.DataFrame(
        confusion_matrix(y_train, predictions),
        index=[f"Actual {label}" for label in labels],
        columns=[f"{label}" for label in labels]
    )

    return confus_matrix


def plot_full_confusion_matrix(full_tree, X_train, y_train):
    """Create a confusion matrix for the full decision-tree model.

    Parameters
    ----------
    full_tree : sklearn estimator
        Fitted decision-tree model using all available features.
    X_train : pandas.DataFrame
        Training feature data.
    y_train : pandas.Series
        True training target categories.

    Returns
    -------
    pandas.DataFrame
        Confusion matrix with human-readable tea-category labels.
    """
    full_predictions = full_tree.predict(X_train)

    labels = np.array([label.removesuffix(' Tea') for label in full_tree.classes_])

    full_confus_matrix = pd.DataFrame(
        confusion_matrix(y_train, full_predictions),
        index=[f"Actual {label}" for label in labels],
        columns=[f"{label}" for label in labels]
    )

    return full_confus_matrix


def plot_caffeine_level_distribution(train_df):
    """Create a normalized caffeine-level distribution chart by tea category.

    Parameters
    ----------
    train_df : pandas.DataFrame
        Training data containing ``category`` and ``caffeine_level`` columns.

    Returns
    -------
    alt.Chart
        Normalized stacked bar chart of caffeine levels within each category.
    """
    chart2 = alt.Chart(train_df, width = 300, height = 250).mark_bar().encode(
        y=alt.Y("category:N", title="Tea category"),
        x=alt.X("count():Q", stack="normalize",
                title="Proportion within category",
                axis=alt.Axis(format=".0%")),
        color=alt.Color("caffeine_level:N", title="Caffeine level")
    )

    return chart2


@click.command()
@click.option("--load-train", default="../data/processed/tea_train.csv", help="Path to the input CSV file.")
@click.option("--load-score", default="../results/tables/model_result.csv", help="Path to the model scores CSV file.")
@click.option("--output", default="../results", help="Directory to the output files.")
def main(load_train, load_score, output):
    """Train the tea-category models and save comparison outputs.

    This command runs model analysis, writes validation and caffeine-distribution
    charts, and exports confusion matrices for the two decision-tree models.

    Parameters
    ----------
    load_train : str
        Path to the training CSV file.
    load_score : str
        Path to the model scores CSV file.
    output : str
        Destination path for the model-results CSV file.
    """
    image_path = Path(output)/"figures"

    # Save charts
    scores = pd.read_csv(load_score, index_col=0)
    train_data = pd.read_csv(load_train)
    
    chart = plot_validation_accuracy(scores)
    chart.save(image_path/"validation_accuracy_chart.png", scale_factor=2)
    caffeine_dist_chart = plot_caffeine_level_distribution(train_data)
    caffeine_dist_chart.save(image_path/"caffeine_level_distribution_chart.png", scale_factor=2)

    # Load saved models
    model_path = Path(output)/"models"
    results = type('obj', (object,), {'models': {}, 'scores': {}})()
    for model_file in model_path.glob("*.pkl"):
        model_name = model_file.stem
        with open(model_file, "rb") as f:
            results.models[model_name] = pickle.load(f)


    X_train = train_data.drop("category", axis=1)
    y_train = train_data["category"]

    table_path = Path(output)/"tables"

    # Save confusion matrices
    conf_matrix = plot_confusion_matrix(results.models["Caffeine-Only Decision Tree"], X_train, y_train)
    conf_matrix.to_csv(table_path/"confusion_matrix.csv")
    full_conf_matrix = plot_full_confusion_matrix(results.models["Full Decision Tree"], X_train, y_train)
    full_conf_matrix.to_csv(table_path/"full_confusion_matrix.csv")


if __name__ == "__main__":
    main()