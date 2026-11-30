"""
Validate the Chinese Tea Dataset, and split the validated data into a training and testing set.

Read the raw data, run 11 data validation checks, then write the train and test set into a specified folder path.
Every failed check stops the script before any data is written, because a problem in the raw data needs human review before the next steps run.
The exception is the target-correlation warning in check 10: oxidation is expected to track tea category, so a strong link is reported without stopping the script.
"""

from pathlib import Path

import click
import pandas as pd
import pandera.pandas as pa
from sklearn.model_selection import train_test_split

# Expected feature values referenced from https://chinatea.house/dataset/
FEATURES = ["caffeine_level", "body", "oxidation_level"]
COLUMNS = ["id", "category"] + FEATURES
MAX_MISSING = 0 # We only have 136 samples, so we want to keep every row
MIN_CLASS_COUNT = 2 # Stratified train/test split needs at least 2 rows per tea category
OXIDATION_LEVEL_RANGE = (0, 1)
CAFFEINE_LEVEL_CATEGORIES = ["low", "moderate", "high"]
BODY_CATEGORIES = ["light", "light-medium", "medium", "medium-full", "full"]
TEA_CATEGORIES = ["Oolong Tea", "Green Tea", "White Tea", "Pu'er Tea", "Black Tea", "Yellow Tea", "Dark Tea", "Scented Tea"]
ORDINAL_FEATURES = {"caffeine_level": CAFFEINE_LEVEL_CATEGORIES, "body": BODY_CATEGORIES}
MAX_TARGET_CORRELATION = 0.9
MAX_FEATURE_CORRELATION = 0.9

# Helper function to help with determining feature correlation
def encode_features(df):
    """
    Convert ordinal text features to integer codes so they can be correlated.

    Each level of ``caffeine_level`` and ``body`` is replaced by its position
    in the corresponding level list (e.g. ``"low"`` -> 0, ``"moderate"`` -> 1,
    ``"high"`` -> 2). ``oxidation_level`` is left unchanged.

    Parameters
    ----------
    df : pandas.DataFrame
        Data containing every column in ``FEATURES``.

    Returns
    -------
    pandas.DataFrame
        A copy of the ``FEATURES`` columns with ordinal features encoded as
        integers. Levels not found in ``ORDINAL_FEATURES`` become NaN.
    """
    encoded = df[FEATURES].copy()
    for col, levels in ORDINAL_FEATURES.items():
        encoded[col] = encoded[col].map({level: i for i, level in enumerate(levels)})
    return encoded

def data_validation_presplit(raw_data): 
    """
    Read the raw tea data and run the validation checks that use the full dataset.

    Runs checks 1-9: file format, required columns, empty rows, missing
    values, data types, duplicate ids, oxidation range, category levels,
    and a minimum number of rows per tea category.

    Parameters
    ----------
    raw_data : str
        Path to the raw data file. Must end in ``.csv``.

    Returns
    -------
    pandas.DataFrame
        The validated data, limited to the columns in ``COLUMNS``.

    Raises
    ------
    click.ClickException
        If any check fails. The message describes which check failed and
        where.
    """
    # Check 1: Correct data file format
    if not raw_data.lower().endswith(".csv"):
        raise click.ClickException(f"Expected a .csv file, but got {raw_data}.")
    try:
        data = pd.read_csv(raw_data)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as e:
        raise click.ClickException(f"{raw_data} is not a comma-separated file: {e}")

    # Check 2: Correct column names, at the minimum the data has the columns we need
    missing_columns = set(COLUMNS) - set(data.columns)
    if missing_columns:
        raise click.ClickException(f"Data is missing these columns: {missing_columns}")
    
    data = data[COLUMNS]

    # Check 3: No empty observations
    empty_rows = data.index[data.drop(columns="id", errors="ignore").isna().all(axis="columns")]
    if not empty_rows.empty:
        raise click.ClickException(
            "Empty rows found on these lines of the file: "
            + ", ".join(str(i + 2) for i in empty_rows)
        )

    # Check 4: Missingness not beyond expected threshold
    # We only have 136 samples, so we want to maintain all of them since it's not a large data set
    missing_check = pa.Check(
        lambda column: column.isna().mean() <= MAX_MISSING,
        # otherwise pandera drops the missing values before it counts them
        ignore_na=False,
        error="Missing values found.",
    )
    low, high = OXIDATION_LEVEL_RANGE

    schema = pa.DataFrameSchema(
        {
            # Check 5: correct data types (str for id/labels, float for oxidation)
            # Check 6: no duplicate observations (the same tea listed twice)
            "id": pa.Column(str, missing_check, unique=True, nullable=True),
            # Check 8: correct category levels
            "category": pa.Column(
                str, [missing_check, pa.Check.isin(TEA_CATEGORIES)], nullable=True
            ),
            "caffeine_level": pa.Column(
                str, [missing_check, pa.Check.isin(CAFFEINE_LEVEL_CATEGORIES)], nullable=True
            ),
            "body": pa.Column(
                str, [missing_check, pa.Check.isin(BODY_CATEGORIES)], nullable=True
            ),
            # Check 7: no outlier or anomalous values (0 <= x <= 1)
            "oxidation_level": pa.Column(
                float, [missing_check, pa.Check.between(low, high)], nullable=True, coerce=True
            ),
        },
        strict=True,
        ordered=True,
    )
    
    # lazy=True: run all the checks and report every failure, not only the first
    try:
        data = schema.validate(data, lazy=True)
    except pa.errors.SchemaErrors as e:
        failures = e.failure_cases[["column", "check", "failure_case", "index"]]
        raise click.ClickException(
            f"The raw data failed validation:\n{failures.to_string(index=False)}"
        )

    # Check 9: Target/response variable follows expected distribution
    # Stop if any category has fewer than 2 rows, since the stratified split needs at least 2 per tea category
    class_counts = data["category"].value_counts().reindex(TEA_CATEGORIES, fill_value=0)
    if class_counts.min() < MIN_CLASS_COUNT:
        raise click.ClickException(
            f"These tea categories have fewer than {MIN_CLASS_COUNT} rows, so a stratified "
            "train/test split isn't possible:\n"
            f"{class_counts[class_counts < MIN_CLASS_COUNT].to_string()}"
        )

    return data

def data_split(data, seed):
    """
    Split the validated data into training and test sets.

    The ``id`` column is dropped, and the split is stratified on
    ``category`` so each tea category keeps the same share in both sets.

    Parameters
    ----------
    data : pandas.DataFrame
        Validated data returned by ``data_validation_presplit``.
    seed : int
        Random seed for the split, for reproducibility.

    Returns
    -------
    tea_train : pandas.DataFrame
        Training set (80% of the rows).
    tea_test : pandas.DataFrame
        Test set (20% of the rows).
    """
    # Drop id column since it is not a feature:
    tea_data = data.drop(columns="id")

    # Split data into training (80%) and test (20%) sets
    tea_train, tea_test = train_test_split(
        tea_data, train_size=0.80, stratify=tea_data["category"], random_state=seed
    )

    return tea_train, tea_test

def data_validation_postsplit(train_data):
    """
    Run the correlation checks on the training set.

    Run this on the training set only, so the test set has no influence on
    modelling decisions. Runs check 10 (no constant features, and a warning
    for strong target-feature correlations) and check 11 (no strong
    correlations between features).

    Parameters
    ----------
    train_data : pandas.DataFrame
        Training set returned by ``data_split``.

    Returns
    -------
    None

    Raises
    ------
    click.ClickException
        If a feature has only one value, or two features have an absolute
        Spearman correlation above ``MAX_FEATURE_CORRELATION``.

    Notes
    -----
    Prints a warning to stderr when a feature's absolute Spearman
    correlation with a tea category exceeds ``MAX_TARGET_CORRELATION``.
    This doesn't stop the script, because oxidation is expected to track
    tea category.
    """
    # Check 10: No anomalous correlations between target/response variable and features/explanatory variables
    # We also check if there are any constant features (only have one value)
    constant = [c for c in FEATURES if train_data[c].nunique() == 1]
    if constant:
        raise click.ClickException(
            f"These features have only one value: {', '.join(constant)}"
        )

    encoded = encode_features(train_data)

    # One yes/no column per tea category, compared against each feature.
    # We use method="spearman", because caffeine_level and body are ordered labels, not measurements.
    is_category = pd.get_dummies(train_data["category"]).astype(int)
    target_correlations = (
        pd.DataFrame(
            {cat: encoded.corrwith(is_category[cat], method="spearman") for cat in is_category}
        )
        .abs()
        .stack()
    )

    anomalous = target_correlations[target_correlations > MAX_TARGET_CORRELATION]

    # Warning: tea categories are partly defined by oxidation, so a strong link between them is expected and isn't data leakage
    if not anomalous.empty:
        click.secho(
            "Warning: strong correlations between the target and these features. "
            "Check that they reflect how the tea categories are defined, not a data problem:\n"
            f"{anomalous.to_string()}",
            fg="yellow",
            err=True,
        )

    # Check 11: No anomalous correlations between features/explanatory variables
    correlations = encoded.corr(method="spearman").abs()
    anomalous = []
    for i, first in enumerate(FEATURES):
        for second in FEATURES[i + 1 :]:
            if correlations.loc[first, second] > MAX_FEATURE_CORRELATION:
                anomalous.append(
                    f"{first} and {second}: {correlations.loc[first, second]:.4f}"
                )
    if anomalous:
        raise click.ClickException(
            "Anomalous correlations between these features:\n" + "\n".join(anomalous)
        )

def export_datasets(train_data, test_data, write_to):
    """
    Write the training and test sets to CSV files.

    Parameters
    ----------
    train_data : pandas.DataFrame
        Training set, saved as ``tea_train.csv``.
    test_data : pandas.DataFrame
        Test set, saved as ``tea_test.csv``.
    write_to : str or pathlib.Path
        Folder to save the files in. Created, along with any missing
        parent folders, if it doesn't exist.

    Returns
    -------
    None
    """
    write_to = Path(write_to)
    write_to.mkdir(parents=True, exist_ok=True)
    train_data.to_csv(write_to / "tea_train.csv", index=False)
    test_data.to_csv(write_to / "tea_test.csv", index=False)

@click.command()
@click.option(
    "--raw-data",
    type=click.Path(exists=True, dir_okay=False),
    required=True,
    help="Path to the raw data file (.csv).",
)
@click.option(
    "--write-to",
    type=click.Path(file_okay=False),
    required=True,
    help="Folder to save the training and test data in "
    "(created if it doesn't exist).",
)
@click.option(
    "--seed",
    type=int,
    default=522,
    show_default=True,
    help="Random seed for the train/test split.",
)
def main(raw_data, write_to, seed):
    """
    Validate the Chinese Tea Dataset and save stratified train/test splits.

    \f
    Runs the pre-split validation checks (1-9), splits the data 80/20
    stratified by tea category, runs the post-split correlation checks
    (10-11) on the training set, and writes both sets to ``write_to``.
    No files are written if any check fails.

    Parameters
    ----------
    raw_data : str
        Path to the raw tea data file (.csv).
    write_to : str
        Folder to save ``tea_train.csv`` and ``tea_test.csv`` in. Created if
        it doesn't exist.
    seed : int
        Random seed for the train/test split. Default is 522.

    Returns
    -------
    None

    Raises
    ------
    click.ClickException
        If any validation check fails.
    """
    validated_data = data_validation_presplit(raw_data)
    tea_train, tea_test = data_split(validated_data, seed)
    data_validation_postsplit(tea_train)
    export_datasets(tea_train, tea_test, write_to)
    
if __name__ == "__main__":
    main()