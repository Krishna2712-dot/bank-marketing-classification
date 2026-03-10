# Bank Marketing Classification

Predicting whether bank clients will subscribe to a term deposit using supervised machine learning models — Decision Tree, Naive Bayes, and K-Nearest Neighbors (KNN) — on the UCI Bank Marketing Dataset.

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Preprocessing](#preprocessing)
- [Models](#models)
- [Results](#results)
- [Dependencies](#dependencies)
- [Usage](#usage)
- [Project Structure](#project-structure)

## Project Overview

Banks frequently run direct marketing campaigns (via phone calls) to encourage clients to subscribe to term deposits. Predicting which clients are likely to subscribe helps allocate marketing resources more effectively and improve campaign success rates.

This project builds and compares three supervised classification models to predict whether a client will subscribe (`yes`) or not (`no`) to a term deposit. The pipeline covers data loading, cleaning, encoding, scaling, model training, evaluation, and visualization — all in a single Python script.

## Dataset

- **Source:** [UCI Bank Marketing Dataset](https://archive.ics.uci.edu/ml/datasets/Bank+Marketing)
- **File:** `bank-full.csv`
- **Samples:** 45,211 rows × 17 columns

### Features

| Feature | Type | Description |
|---|---|---|
| `age` | Numeric | Client age in years |
| `job` | Categorical | Type of job (admin, blue-collar, technician, etc.) |
| `marital` | Categorical | Marital status (married, single, divorced) |
| `education` | Categorical | Education level (primary, secondary, tertiary, unknown) |
| `default` | Binary | Has credit in default? (yes/no) |
| `balance` | Numeric | Average yearly balance in euros |
| `housing` | Binary | Has a housing loan? (yes/no) |
| `loan` | Binary | Has a personal loan? (yes/no) |
| `contact` | Categorical | Contact communication type (cellular, telephone, unknown) |
| `day` | Numeric | Last contact day of the month |
| `month` | Categorical | Last contact month of the year |
| `duration` | Numeric | Last contact duration in seconds |
| `campaign` | Numeric | Number of contacts during this campaign |
| `pdays` | Numeric | Days since last contact from a previous campaign (-1 = not contacted) |
| `previous` | Numeric | Number of contacts before this campaign |
| `poutcome` | Categorical | Outcome of the previous campaign |
| **`y`** | **Binary** | **Target — subscribed to a term deposit? (yes/no)** |

### Class Distribution

| Class | Count | Percentage |
|---|---|---|
| No | 39,922 | 88.3% |
| Yes | 5,289 | 11.7% |

The dataset is **imbalanced**, with roughly 88% of clients not subscribing.

## Preprocessing

1. **Missing-value handling** — Entries marked as `unknown` are replaced with `NaN` and the corresponding rows are dropped, resulting in approximately 7,842 clean samples. *Note:* This is a significant reduction (~83%) from the original 45,211 rows, primarily caused by the large number of `unknown` values in the `poutcome` and `contact` columns. Future work could explore imputation strategies to retain more data.
2. **Label encoding** — All categorical features are converted to integers using `LabelEncoder`.
3. **Feature scaling** — Features are standardized (zero mean, unit variance) using `StandardScaler`.
4. **Train-test split** — 80/20 split with `random_state=42` for reproducibility.

## Models

| Model | Algorithm | Key Hyperparameters |
|---|---|---|
| Decision Tree | `DecisionTreeClassifier` | `random_state=42` |
| Naive Bayes | `GaussianNB` | Default |
| K-Nearest Neighbors | `KNeighborsClassifier` | `n_neighbors=5` |

## Results

### Performance Comparison

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| **KNN** | **81.1%** | 61.8% | 47.8% | 53.9% |
| Decision Tree | 78.9% | 54.2% | 55.5% | 54.8% |
| Naive Bayes | 78.9% | 53.3% | 68.5% | **60.0%** |

### Key Takeaways

- **KNN** achieves the highest overall accuracy (81.1%).
- **Naive Bayes** delivers the best F1-score (60.0%) and the highest recall (68.5%) for the positive class, making it the most balanced model for identifying actual subscribers.
- **Decision Tree** provides moderate, well-rounded performance across all metrics.
- All models show lower performance on the minority class (subscribed = yes) due to class imbalance.

### Visualizations

The script generates:
- A **bar chart** comparing accuracy, precision, recall, and F1-score across all three models.
- **Confusion matrix heatmaps** for each model.

## Dependencies

- Python 3.x
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn

Install all dependencies with:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

## Usage

1. Clone the repository:

   ```bash
   git clone https://github.com/Krishna2712-dot/bank-marketing-classification.git
   cd bank-marketing-classification
   ```

2. Install the required libraries:

   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn
   ```

3. Run the script:

   ```bash
   python "krishna_dm_cia_4(bank_marketing).py"
   ```

   The script will load the dataset, preprocess the data, train all three models, print classification reports, and display comparison charts.

## Project Structure

```
bank-marketing-classification/
├── README.md                                 # Project documentation
├── bank-full.csv                             # UCI Bank Marketing dataset
└── krishna_dm_cia_4(bank_marketing).py       # End-to-end ML pipeline
```
