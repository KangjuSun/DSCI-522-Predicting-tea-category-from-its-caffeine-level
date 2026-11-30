"""
Clean and validate the Chinese Tea Dataset, and split the cleaned data into a training and testing set.

Read the raw data, run 11 data validation checks, then write the train and test set into a specified folder path.
Every failed check stops the script with an error before any data is written, because a problem in the raw data needs a human
approval before we proceed with the next steps/scripts.
"""

from pathlib import Path

import click
import pandas as pd
import pandera.pandas as pa
from sklearn.model_selection import train_test_split

# Expected feature values referenced from https://chinatea.house/dataset/
FEATURES = ["caffiene_level", "body", "oxidation_level"]
COLUMNS = ["id", "category"] + FEATURES
OXIDATION_LEVEL_RANGE = (0, 1)
CAFFEINE_LEVEL_CATEGORIES = ["low", "moderate", "high"]
BODY_CATEGORIES = ["light", "light-medium", "medium", "medium-full", "full"]

def data_validation(raw_data): 
    data = raw_data.copy()
    # Check 1: Correct data file format

    # Check 2: Correct column names

    # Check 3: No empty observations

    # Check 4: Missingness not beyond expected threshold

    # Check 5: Correct data types in each column

    # Check 6: No duplicate observations

    # Check 7: No outlier or anomalous values

    # Check 8: Correct category levels (i.e., no string mismatches, or single values)

    # Check 9: Target/response variable follows expected distribtion

    # Check 10: No anomalous correlations between target/response variable and features/explanatory variables

    # Check 11: No anomalous correlations between features/explanatory variables
    return data

def data_split(data):
    return None