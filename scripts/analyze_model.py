"""Train three classification models and calculate cross validation scores.

Fit and tune decision tree models for optimal max_depth hyperparamter. Compare dummy 
classifier results with caffeine-only decision tree and more complex decision tree.
"""

import click
from pathlib import Path
import pandas as pd
import pickle

from sklearn.dummy import DummyClassifier
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import OrdinalEncoder
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier

from validate_split_data import CAFFEINE_LEVEL_CATEGORIES, BODY_CATEGORIES


class ModelResult:
    """Train, compare, and evaluate tea-category classifiers.

    The class evaluates a most-frequent baseline, a decision tree using
    caffeine level, and a full decision tree using caffeine level and body.

    Parameters
    ----------
    cv : int or cross-validation splitter
        Cross-validation strategy used to score the models.
    scoring : str or callable
        Scorer passed to scikit-learn model-selection functions.
    random_state : int
        Seed used to make stochastic model training reproducible.
    """

    def __init__(self, cv, scoring, random_state):
        """Initialize model settings and ordered categorical encodings."""
        self.cv = cv
        self.scoring = scoring
        self.random_state = random_state
        self.param_grid = {"decisiontreeclassifier__max_depth": list(range(1, 10))}

        self.caffeine_level_order = CAFFEINE_LEVEL_CATEGORIES
        self.body_order = BODY_CATEGORIES

        self.scores = {}
        self.models = {}
        self.best_model_name = None

    def update_best_model(self, name):
        """Record a model as the current best based on cross-validation score.

        Parameters
        ----------
        model : estimator
            Fitted estimator with a ``best_score_`` or ``score`` attribute.
        name : str
            Display name used for this model in the results table.
        """
        if self.best_model_name is None or self.scores[name]["CV Score"] > self.scores[self.best_model_name]["CV Score"]:
            self.best_model_name = name

    def fit_dummy(self, X_train, y_train):
        """Fit a most-frequent baseline classifier and record its scores.

        Parameters
        ----------
        X_train : pandas.DataFrame
            Training feature data.
        y_train : pandas.Series
            Training target categories.

        Returns
        -------
        str
            Confirmation of the class selected by the baseline classifier.
        """
        dummy = DummyClassifier(strategy="most_frequent")
        dummy.fit(X_train, y_train)

        self.scores["Dummy"] = {
            "Train Score": dummy.score(X_train, y_train),
            "CV Score": cross_val_score(dummy, X_train, y_train, cv=self.cv, scoring=self.scoring).mean()
        }

        self.models["Dummy"] = dummy
        self.update_best_model("Dummy")
        return f"Chosen {dummy.predict(X_train[:1])[0]}."

    def fit_decision_tree(self, X_train, y_train):
        """Fit and tune a decision tree using caffeine level only.

        Caffeine levels are ordinal-encoded according to their predefined
        category order. The maximum tree depth is selected with grid search
        and cross-validation.

        Parameters
        ----------
        X_train : pandas.DataFrame
            Training feature data containing ``caffeine_level``.
        y_train : pandas.Series
            Training target categories.

        Returns
        -------
        str
            The maximum depth selected for the best decision tree.
        """
        caffeine_preprocessor = make_column_transformer(
            (OrdinalEncoder(categories=[self.caffeine_level_order]), ["caffeine_level"],),
            remainder="drop"
        )

        tree = GridSearchCV(
            make_pipeline(caffeine_preprocessor, DecisionTreeClassifier(random_state=self.random_state)),
            param_grid=self.param_grid,
            cv=self.cv,
            scoring=self.scoring,
            return_train_score=True,
            n_jobs=-1,
        )
        tree.fit(X_train, y_train)

        self.scores["Caffeine-Only Decision Tree"] = {
            "Train Score": tree.cv_results_["mean_train_score"][tree.best_index_],
            "CV Score": tree.best_score_
        }

        self.models["Caffeine-Only Decision Tree"] = tree
        self.update_best_model("Caffeine-Only Decision Tree")
        return f"Best tree depth: {tree.best_params_['decisiontreeclassifier__max_depth']}"

    def fit_full_decision_tree(self, X_train, y_train):
        """Fit and tune a decision tree using all available features.

        Caffeine level and body are ordinal-encoded using their predefined
        category orders; all remaining columns are passed through unchanged.

        Parameters
        ----------
        X_train : pandas.DataFrame
            Training feature data.
        y_train : pandas.Series
            Training target categories.

        Returns
        -------
        str
            The maximum depth selected for the best full decision tree.
        """
        full_preprocessor = make_column_transformer(
            (
                OrdinalEncoder(categories=[self.caffeine_level_order, self.body_order]),
                ["caffeine_level", "body"],
            ),
            remainder="passthrough",
        )

        full_tree = GridSearchCV(
            make_pipeline(full_preprocessor, DecisionTreeClassifier(random_state=self.random_state)),
            param_grid=self.param_grid,
            cv=self.cv,
            scoring=self.scoring,
            return_train_score=True,
            n_jobs=-1,
        )
        full_tree.fit(X_train, y_train)

        self.scores["Full Decision Tree"] = {
            "Train Score": full_tree.cv_results_["mean_train_score"][full_tree.best_index_],
            "CV Score": full_tree.best_score_
        }

        self.models["Full Decision Tree"] = full_tree
        self.update_best_model("Full Decision Tree")
        return f"Best tree depth: {full_tree.best_params_['decisiontreeclassifier__max_depth']}"

    def test_best_model(self, X_test, y_test):
        """Evaluate the best fitted model on held-out test data.

        Parameters
        ----------
        X_test : pandas.DataFrame
            Test feature data.
        y_test : pandas.Series
            Test target categories.

        Notes
        -----
        If no model has been fitted, this method exits without adding a test
        score to ``result``.
        """
        if self.best_model_name is None:
            return

        test_score = self.models[self.best_model_name].score(X_test, y_test)
        self.scores[self.best_model_name]["Test Score"] = test_score

@click.command()
@click.option("--cv", default=3, help="Number of cross-validation folds.")
@click.option("--scoring", default="accuracy", help="Scoring method for model evaluation.")
@click.option("--seed", default=42, help="Random state for reproducibility.")
@click.option("--load-train", default="../data/processed/tea_train.csv", help="Path to the input CSV file.")
@click.option("--load-test", default="../data/processed/tea_test.csv", help="Path to the test CSV file.")
@click.option("--output", default="../results/", help="Directory to the output files.")
def analyze(cv, scoring, seed, load_train, load_test, output):
    """Train and compare tea-category models, then save their scores.

    The command loads training and test CSV files, fits a most-frequent
    baseline and two decision-tree configurations, selects the model with the
    highest cross-validation score, evaluates it on the test set, and writes
    the resulting scores to a CSV table.

    Parameters
    ----------
    cv : int
        Number of cross-validation folds.
    scoring : str
        Scikit-learn scoring name used for model evaluation.
    seed : int
        Random seed used to make decision-tree training reproducible.
    load_train : str
        Path to the training CSV file.
    load_test : str
        Path to the test CSV file.
    output : str
        Destination path for the model-results CSV file.
    """
    data = pd.read_csv(load_train)
    X_train = data.drop("category", axis=1)
    y_train = data["category"]

    results = ModelResult(cv=cv, scoring=scoring, random_state=seed)

    results.fit_dummy(X_train, y_train)
    results.fit_decision_tree(X_train, y_train)
    results.fit_full_decision_tree(X_train, y_train)

    test_data = pd.read_csv(load_test)
    X_test = test_data.drop("category", axis=1)
    y_test = test_data["category"]
    results.test_best_model(X_test, y_test)

    # Convert the model results dictionary to a DataFrame and save it to a CSV file.
    table_path = Path(output)/"tables"
    image_path = Path(output)/"figures"
    model_path = Path(output)/"models"
    table_path.mkdir(parents=True, exist_ok=True)
    image_path.mkdir(parents=True, exist_ok=True)
    model_path.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame.from_dict(results.scores, orient="index")
    df = df.fillna("Not Evaluated")
    df.to_csv(table_path/"model_result.csv")

    # Save all trained models to the models directory
    for model_name, model in results.models.items():
        model_file = model_path/f"{model_name}.pkl"
        with open(model_file, "wb") as f:
            pickle.dump(model, f)

    return X_train, y_train, results, table_path, image_path


if __name__ == "__main__":
    analyze()