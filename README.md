# DSCI 522: Predicting tea category from its caffeine level

**DSCI 522 Team 12**

Authors: **Clarissa Nada Dahjan, Julia Gorospe, Kangju Sun, Yingwen Liu**

## Summary

We used the [Chinese Tea Dataset](https://chinatea.house/dataset/) to ask whether a Chinese tea's caffiene level can predict its category. The dataset describes 136 Chinese teas, and we compared three classifiers: a baseline that always predicts the most common category, a decision tree that uses only caffeine level (low / moderate / high), and a decision tree that also uses body and oxidation levels as features. Using a 3-fold cross-validation on the traiing data, the baseline reached 25.9% accuracy and the caffeine-only model had an accuracy of 44.4%. Adding body and oxidation level as feartures increased its accuracy to 88.0%, reaching 78.6% on the test set. From this, we see that caffeine level alone does a poor job of telling tea categories apart, mostly because most teas are labelled with "moderate" caffeine levels in this data set. 

## Report

The final report can be found [here in PDF format](analysis/tea-category-predictor.pdf).

Also available online at [GitHub Pages](https://ubc-mds-2026-27.github.io/DSCI-522-Predicting-tea-category-from-its-caffeine-level/).

## Dependencies

We use [Docker](https://www.docker.com/) to run the analysis with the same software and package versions. The image is published on Docker Hub at [xilillusion/dsci-522-predicting-tea-category-from-its-caffeine-level](https://hub.docker.com/r/xilillusion/dsci-522-predicting-tea-category-from-its-caffeine-level).

This installs uv, Quarto, and Python with the packages listed in [`pyproject.toml`](https://github.com/UBC-MDS-2026-27/DSCI-522-Predicting-tea-category-from-its-caffeine-level/blob/main/pyproject.toml) where exact versions are locked in [`uv.lock`](https://github.com/UBC-MDS-2026-27/DSCI-522-Predicting-tea-category-from-its-caffeine-level/blob/main/uv.lock).

## Running the Project

Before continuing, check the [Dependencies](#dependencies) section for how this project uses Docker and Docker images.

If this is your first time running the project, install and start [Docker](https://docs.docker.com/engine/install/) or [Docker Desktop](https://docs.docker.com/desktop/).

Then, clone this repository and move into it:

   ``` bash
   git clone https://github.com/UBC-MDS-2026-27/DSCI-522-Predicting-tea-category-from-its-caffeine-level.git
   cd DSCI-522-Predicting-tea-category-from-its-caffeine-level
   ```

Once cloned, execute the following commands from the root of this repository.

### 1. Make an ssh key

If you don't have an ssh key yet, make one with the following command and press Enter at each question that it prompts you. This key is what gives you access to the Docker container.

``` bash
ssh-keygen -t ed25519
```

### 2. Download the Docker image

Download the [image](https://hub.docker.com/r/xilillusion/dsci-522-predicting-tea-category-from-its-caffeine-level)

``` bash
docker compose pull
```

### 3. Run the analysis

The analysis is split into five scripts. Run them in this order, because each script reads files that an earlier one wrote. Each command is one line, so it works in any terminal on Mac, Windows and Linux. Because of `--rm`, the container is removed by itself when a command finishes, so there is nothing to stop afterwards.

First, download the raw data from the [Chinese Tea Dataset](https://chinatea.house/dataset/) (you need an internet connection). If `data/raw/chinese-tea-dataset.csv` already exists, the script skips the download:

``` bash
docker compose run --rm analysis-env uv run python scripts/download_data.py --url https://chinatea.house/data/chinese-tea-dataset.csv --write-to data/raw
```

Next, validate the data and split them into training and test sets. If the data fail a validation check, this script stops with an error:

``` bash
docker compose run --rm analysis-env uv run python scripts/validate_split_data.py --raw-data data/raw/chinese-tea-dataset.csv --write-to data/processed --seed 522
```

Then make the summary table and figure for the exploratory data analysis:

``` bash
docker compose run --rm analysis-env uv run python scripts/eda.py --train-data data/processed/tea_train.csv --write-table-to results/tables --write-figure-to results/figures
```

Fit the baseline and the two decision tree models, compare them with cross-validation, and score the best model on the test data:

``` bash
docker compose run --rm analysis-env uv run python scripts/analyze_model.py --load-train data/processed/tea_train.csv --load-test data/processed/tea_test.csv --output results
```

Finally, make the result figures and the confusion matrices from the saved models:

``` bash
docker compose run --rm analysis-env uv run python scripts/get_result.py --load-train data/processed/tea_train.csv --load-score results/tables/model_result.csv --output results
```

The scripts replace the files in `data/` and `results/`. To see what the arguments of a script mean, run it with `--help`.

### 4. Render the report

``` bash
docker compose run --rm analysis-env uv run quarto render
```

The report shows the figures and tables in `results/` and computes nothing itself, so run step 3 first. It is written to `analysis/tea-category-predictor.html` and `analysis/tea-category-predictor.pdf`, replacing the versions in this repository.


## Running Tests

```bash
docker compose run --rm analysis-env uv run python -m pytest
```

## Contributing
Please see [CONTRIBUTING.md](CONTRIBUTING.md) if you are interested in changing any part of this repository (e.g., update the analysis, the published report, or add a package).


## AI Usage Statement

We used a mix of Claude and ChatGPT to help with data analysis, explain the logic, review our workflow, and check our code. All code and suggested changes were reviewed and tested by team members before being pushed to the repository. We take full responsibility for the content of this repository.

Example prompts:

- "Explain the logic of this code."
- "Check if our analysis steps make sense."
- "Check the Python code for errors."
- "Can you proofread this sentence to check if it makes sense, and if it is an effective statement?"

## License

Code within the Tea Category Predictor report is licensed under the MIT License, and the report's contents are licensed under the CC BY-NC-ND 4.0. If reusing or mentioning contents in this report, please provide attribution and link to this repository. Please see our [license document](LICENSE.md) for more details

## References
Chen, L., Liu, F., Yang, Y., Tu, Z., Lin, J., Ye, Y., Xu, P. (2021). Oxygen-enriched fermentation improves the taste of black tea by reducing the bitter and astringent metabolites. *Food Research International, 148, Article 110613. Available from: https://doi.org/10.1016/j.foodres.2021.110613

China Tea House. Chinese Tea Dataset. Accessed Nov 16, 2026. Available from: <https://chinatea.house/dataset/>

Oliveira, Rafaela. (2012). Quantification of catechins and caffeine from green tea (Camellia sinensis) infusions, extract, and ready-to-drink beverages. Food Science and Technology. 32. 163-166. 10.1590/S0101-20612012005000009. 

Yong, L., Song, Y., Xiao, X., Sui, H., Xu, H., Tan, R., Yang, X., Song, J., Li, J., & Wei, S. (2022). Quantitative probabilistic assessment of caffeine intake from tea in Chinese adult consumers based on nationwide caffeine content determination and tea consumption survey. *Food and Chemical Toxicology, 165*, Article 113102. <https://doi.org/10.1016/j.fct.2022.113102>

Zhang, S., Jin, J., Chen, J., Ercisli, S., & Chen, L. (2022). Purine alkaloids in tea plants: Component, biosynthetic mechanism and genetic variation. *Beverage Plant Research, 2*, Article 13. <https://doi.org/10.48130/BPR-2022-0013>

