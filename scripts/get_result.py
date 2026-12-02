"""Generate model comparison charts and confusion matrices."""

import click
import altair as alt
import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix

from analyze_model import analyze


def plot_validation_accuracy(result):
    """Create a bar chart of cross-validation accuracy for each model.

    Parameters
    ----------
    result : dict
        Mapping of model names to dictionaries containing a ``CV Score``.

    Returns
    -------
    alt.Chart
        Bar chart comparing validation accuracy across the models.
    """
    plot_data = pd.DataFrame({
        "Model": ["Dummy classifier", "Caffeine-only decision tree", "Full decision tree"],
        "Validation accuracy": [
            result["Dummy"]["CV Score"],
            result["Caffeine-Only Decision Tree"]["CV Score"],
            result["Full Decision Tree"]["CV Score"]
        ]
    })

    chart = alt.Chart(plot_data, width = 100, height = 50).mark_bar().encode(
        y=alt.Y("Model:N", sort='x', title="Model"),
        x=alt.X("Validation accuracy:Q", title="Validation accuracy",
                axis=alt.Axis(format=".0%"))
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
    chart2 = alt.Chart(train_df, width = 100, height = 150).mark_bar().encode(
        y=alt.Y("category:N", title="Tea category"),
        x=alt.X("count():Q", stack="normalize",
                title="Proportion within category",
                axis=alt.Axis(format=".0%")),
        color=alt.Color("caffeine_level:N", title="Caffeine level")
    )

    return chart2


@click.command()
@click.option("--cv", default=3, help="Number of cross-validation folds.")
@click.option("--scoring", default="accuracy", help="Scoring method for model evaluation.")
@click.option("--seed", default=42, help="Random state for reproducibility.")
@click.option("--load-train", default="../data/processed/tea_train.csv", help="Path to the input CSV file.")
@click.option("--load-test", default="../data/processed/tea_test.csv", help="Path to the test CSV file.")
@click.option("--output", default="../data/results/", help="Directory to the output files.")
def main(cv, scoring, seed, load_train, load_test, output):
    """Train the tea-category models and save comparison outputs.

    This command runs model analysis, writes validation and caffeine-distribution
    charts, and exports confusion matrices for the two decision-tree models.

    Parameters
    ----------
    cv : int
        Number of cross-validation folds.
    scoring : str
        Scikit-learn scoring name used for model evaluation.
    seed : int
        Random seed used for reproducible training.
    load_train : str
        Path to the training CSV file.
    load_test : str
        Path to the test CSV file.
    output : str
        Destination path for the model-results CSV file.
    """
    X_train, y_train, results, table_path, image_path = analyze.callback(
        cv=cv,
        scoring=scoring,
        seed=seed,
        load_train=load_train,
        load_test=load_test,
        output=output,
    )

    # Save charts
    chart = plot_validation_accuracy(results.scores)
    chart.save(image_path/"validation_accuracy_chart.png")
    caffeine_dist_chart = plot_caffeine_level_distribution(pd.read_csv(load_train))
    caffeine_dist_chart.save(image_path/"caffeine_level_distribution_chart.png")

    # Save confusion matrices
    conf_matrix = plot_confusion_matrix(results.models["Caffeine-Only Decision Tree"], X_train, y_train)
    conf_matrix.to_csv(table_path/"confusion_matrix.csv")
    full_conf_matrix = plot_full_confusion_matrix(results.models["Full Decision Tree"], X_train, y_train)
    full_conf_matrix.to_csv(table_path/"full_confusion_matrix.csv")


if __name__ == "__main__":
    main()