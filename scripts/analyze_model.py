import pandas as pd
import click

from sklearn.dummy import DummyClassifier
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import OrdinalEncoder
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier

class ModelResult:
    caffeine_level_order = ["low", "moderate", "high"]
    body_order = ["light", "light-medium", "medium", "medium-full", "full"]
    
    def __init__(self, cv, scoring, random_state):
        """
        Initialize the model result object with cross-validation settings, scoring metric, and random state.
        """
        self.cv = cv
        self.scoring = scoring
        self.random_state = random_state
        self.param_grid = {"decisiontreeclassifier__max_depth": list(range(1, 10))}

        self.result = {}
        self.best_model = None
        self.best_model_name = None

    def update_best_model(self, model, name):
        """
        Update the best model if the current model has a higher cross-validation score.
        """
        if self.best_model is None or model.best_score_ > self.best_model.best_score_:
            self.best_model = model
            self.best_model_name = name

    def fit_dummy(self, X_train, y_train):
        """
        Fit a dummy classifier to the training data and update the results.
        """
        dummy = DummyClassifier(strategy="most_frequent")
        dummy.fit(X_train, y_train)

        self.result["Dummy"] = {
            "Train Score": dummy.score(X_train, y_train),
            "CV Score": cross_val_score(dummy, X_train, y_train, cv=self.cv, scoring=self.scoring).mean()
        }

        self.update_best_model(dummy, "Dummy")
        return f"Chosen {dummy.predict(X_train[:1])[0]}."

    def fit_decision_tree(self, X_train, y_train):
        """
        Fit a decision tree classifier using only the caffeine level feature and update the results.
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

        self.result["Caffeine-Only Decision Tree"] = {
            "Train Score": tree.cv_results_["mean_train_score"][tree.best_index_],
            "CV Score": tree.best_score_
        }

        self.update_best_model(tree, "Caffeine-Only Decision Tree")
        return f"Best tree depth: {tree.best_params_['decisiontreeclassifier__max_depth']}"

    def fit_full_decision_tree(self, X_train, y_train):
        """
        Fit a decision tree classifier using all features and update the results.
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

        self.result["Full Decision Tree"] = {
            "Train Score": full_tree.cv_results_["mean_train_score"][full_tree.best_index_],
            "CV Score": full_tree.best_score_
        }

        self.update_best_model(full_tree, "Full Decision Tree")
        return f"Best tree depth: {full_tree.best_params_['decisiontreeclassifier__max_depth']}"

    def test_best_model(self, X_test, y_test):
        """
        Test the best model on the provided test data and update the results.
        """
        if self.best_model is None:
            return
        
        test_score = self.best_model.score(X_test, y_test)
        self.result[self.best_model_name]["Test Score"] = test_score


@click.command()
@click.option("--cv", default=3, help="Number of cross-validation folds.")
@click.option("--scoring", default="accuracy", help="Scoring method for model evaluation.")
@click.option("--seed", default=42, help="Random state for reproducibility.")
@click.option("--load-train", default="./data/processed/tea_train.csv", help="Path to the input CSV file.")
@click.option("--load-test", default="./data/processed/tea_test.csv", help="Path to the test CSV file.")
@click.option("--write", default="./data/results/tables/model_result.csv", help="Path to the output CSV file.")
def main(cv, scoring, seed, load_train, load_test, write):
    """
    Analyze and compare different models for predicting tea category based on caffeine level and body.
    """
    model = ModelResult(cv=cv, scoring=scoring, random_state=seed)

    data = pd.read_csv(load_train)
    X_train = data.drop("category", axis=1)
    y_train = data["category"]

    model.fit_dummy(X_train, y_train)
    model.fit_decision_tree(X_train, y_train)
    model.fit_full_decision_tree(X_train, y_train)

    test_data = pd.read_csv(load_test)
    X_test = test_data.drop("category", axis=1)
    y_test = test_data["category"]
    model.test_best_model(X_test, y_test)

    df = pd.DataFrame.from_dict(model.result, orient="index")
    df.to_csv(write, index=False)

if __name__ == "__main__":
    main()