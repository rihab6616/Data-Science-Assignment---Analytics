"""
PART 5 — Exploratory Data Analysis & Visualisation                (15 points)
==============================================================================
Course topics: 12 EDA Workflow (overview, univariate, bivariate, multivariate),
               13 Matplotlib (line/bar/hist/scatter, subplots, customisation),
               14 Seaborn (distributions, box/violin, heatmaps)

Scenario
--------
Use ``data/titanic.csv`` to answer: *who survived the Titanic disaster, and
why?* You will compute grouped survival rates and build charts.

Rules for every plotting function
---------------------------------
- Create the figure yourself: ``fig, ax = plt.subplots(...)`` and draw on ``ax``
  (for seaborn pass ``ax=ax``).
- Every axes must have a non-empty title, x-label and y-label.
- RETURN the ``matplotlib.figure.Figure`` (do not call ``plt.show()``).
- If ``save_path`` is given, save the figure there with ``fig.savefig``.

Run your code:      python -m assignment.part5_eda_visualization
                    (charts are written to the outputs/ folder)
Run the tests:      pytest tests/test_part5_eda_visualization.py -v
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, not to a window (needed for CI)

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402,F401
import seaborn as sns  # noqa: E402,F401

from assignment.paths import OUTPUT_DIR, TITANIC_CSV  # noqa: E402


def load_titanic(path=TITANIC_CSV):
    """Load the Titanic dataset into a DataFrame."""
    return pd.read_csv(path)


def survival_rate_by(df, column):
    """Survival rate (%) for each group in ``column``.

    Return a Series indexed by the group values (sorted by index), values are
    the mean of ``Survived`` * 100, rounded to 2 decimals.

    Example: survival_rate_by(df, "Sex") -> female ~74.2, male ~18.89
    """
    return (df.groupby(column)["Survived"].mean() * 100).round(2)


def add_age_group(df):
    """Return a copy of ``df`` with a new ``AgeGroup`` column created with
    ``pd.cut`` using these bins and labels:

        bins   = [0, 12, 18, 35, 60, 120]
        labels = ["Child", "Teen", "Young Adult", "Adult", "Senior"]

    Passengers with missing Age get a missing AgeGroup.
    """
    df = df.copy()
    df["AgeGroup"] = pd.cut(
        df["Age"],
        bins=[0, 12, 18, 35, 60, 120],
        labels=["Child", "Teen", "Young Adult", "Adult", "Senior"],
    )
    return df


def plot_age_distribution(df, save_path=None):
    """Histogram of passenger Age (drop missing ages first), 30 bins."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(df["Age"].dropna(), bins=30)
    ax.set_title("Age Distribution")
    ax.set_xlabel("Age")
    ax.set_ylabel("Number of passengers")
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path)
    return fig


def plot_survival_by_class(df, save_path=None):
    """Bar chart of survival rate (%) for each Pclass (exactly 3 bars).

    Bonus (not graded): add value labels on top of each bar.
    """
    rates = survival_rate_by(df, "Pclass")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(rates.index.astype(str), rates.values)
    ax.set_title("Survival Rate by Passenger Class")
    ax.set_xlabel("Passenger Class (Pclass)")
    ax.set_ylabel("Survival Rate (%)")
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path)
    return fig


def plot_fare_by_class(df, save_path=None):
    """Seaborn box plot of Fare (y) for each Pclass (x)."""
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=df, x="Pclass", y="Fare", ax=ax)
    ax.set_title("Fare Distribution by Passenger Class")
    ax.set_xlabel("Passenger Class (Pclass)")
    ax.set_ylabel("Fare")
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path)
    return fig


def plot_age_vs_fare(df, save_path=None):
    """Scatter plot of Age (x) vs Fare (y), coloured by Survived.

    Include a legend so the reader knows which colour means survived.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(data=df, x="Age", y="Fare", hue="Survived", ax=ax)
    ax.set_title("Age vs. Fare by Survival")
    ax.set_xlabel("Age")
    ax.set_ylabel("Fare")
    ax.legend(title="Survived")
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path)
    return fig


def plot_correlation_heatmap(df, save_path=None):
    """Seaborn heatmap of the correlation matrix of the NUMERIC columns
    (excluding PassengerId), annotated with values (``annot=True``).

    Note: a heatmap's axes have no x/y-label by default; set them anyway,
    e.g. "Feature".
    """
    numeric_df = df.select_dtypes("number")
    if "PassengerId" in numeric_df.columns:
        numeric_df = numeric_df.drop(columns="PassengerId")
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(numeric_df.corr(), annot=True, ax=ax)
    ax.set_title("Numeric Feature Correlations")
    ax.set_xlabel("Feature")
    ax.set_ylabel("Feature")
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path)
    return fig


def create_dashboard(df, save_path=OUTPUT_DIR / "eda_dashboard.png"):
    """Build ONE figure with a 2 x 2 grid of subplots summarising the data:

        [0, 0] Age histogram          [0, 1] Survival rate by Sex (bar)
        [1, 0] Survival rate by Pclass [1, 1] Fare box plot by Pclass

    - Give the whole figure a title with ``fig.suptitle(...)``.
    - Every subplot needs a title, x-label and y-label.
    - Call ``fig.tight_layout()``.
    - Save to ``save_path`` (create the folder if needed) and return the Figure.
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # Top-left: Age histogram
    axes[0, 0].hist(df["Age"].dropna(), bins=30)
    axes[0, 0].set_title("Age Distribution")
    axes[0, 0].set_xlabel("Age")
    axes[0, 0].set_ylabel("Count")

    # Top-right: Survival rate by Sex
    sex_rates = survival_rate_by(df, "Sex")
    axes[0, 1].bar(sex_rates.index.astype(str), sex_rates.values)
    axes[0, 1].set_title("Survival Rate by Sex")
    axes[0, 1].set_xlabel("Sex")
    axes[0, 1].set_ylabel("Survival Rate (%)")

    # Bottom-left: Survival rate by Pclass
    class_rates = survival_rate_by(df, "Pclass")
    axes[1, 0].bar(class_rates.index.astype(str), class_rates.values)
    axes[1, 0].set_title("Survival Rate by Pclass")
    axes[1, 0].set_xlabel("Pclass")
    axes[1, 0].set_ylabel("Survival Rate (%)")

    # Bottom-right: Fare boxplot by Pclass
    sns.boxplot(data=df, x="Pclass", y="Fare", ax=axes[1, 1])
    axes[1, 1].set_title("Fare by Pclass")
    axes[1, 1].set_xlabel("Pclass")
    axes[1, 1].set_ylabel("Fare")

    fig.suptitle("Titanic Survival Overview")
    fig.tight_layout()

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path)
    return fig


if __name__ == "__main__":
    titanic = load_titanic()
    print(survival_rate_by(titanic, "Sex"))
    print(survival_rate_by(titanic, "Pclass"))
    print(survival_rate_by(add_age_group(titanic), "AgeGroup"))

    OUTPUT_DIR.mkdir(exist_ok=True)
    plot_age_distribution(titanic, OUTPUT_DIR / "age_distribution.png")
    plot_survival_by_class(titanic, OUTPUT_DIR / "survival_by_class.png")
    plot_fare_by_class(titanic, OUTPUT_DIR / "fare_by_class.png")
    plot_age_vs_fare(titanic, OUTPUT_DIR / "age_vs_fare.png")
    plot_correlation_heatmap(titanic, OUTPUT_DIR / "correlation_heatmap.png")
    create_dashboard(titanic)
    plt.close("all")
    print("Charts saved to", OUTPUT_DIR)
