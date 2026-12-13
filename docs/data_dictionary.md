
# BankReach AI - Data Dictionary

## Dataset Information

- Dataset: UCI Bank Marketing
- Dataset file: bank.csv
- Source: UCI Machine Learning Repository
- URL: https://archive.ics.uci.edu/dataset/222/bank+marketing
- Original records: 4,521
- Original input features: 16
- Target variables: 1
- Problem type: Binary classification
- Eligible modeling features: 11

## Feature Dictionary

| Feature | Type | Description | Modeling Status |
|---|---|---|---|
| age | Integer | Customer age in years | Included |
| job | Categorical | Customer occupation | Included |
| marital | Categorical | Marital status | Included |
| education | Categorical | Education level | Included |
| default | Binary categorical | Whether the customer has credit in default | Included |
| balance | Integer | Average yearly account balance in euros | Included |
| housing | Binary categorical | Whether the customer has a housing loan | Included |
| loan | Binary categorical | Whether the customer has a personal loan | Included |
| contact | Categorical | Contact communication type | Excluded |
| day | Integer | Last contact day of the month | Excluded |
| month | Categorical | Last contact month of the year | Excluded |
| duration | Integer | Last contact duration in seconds | Excluded |
| campaign | Integer | Number of contacts during the current campaign | Excluded |
| pdays | Integer | Days since previous campaign contact | Included |
| previous | Integer | Number of contacts before the current campaign | Included |
| poutcome | Categorical | Outcome of the previous marketing campaign | Included |
| y | Binary categorical | Whether the customer subscribed to a term deposit | Target |

## Target Encoding

- no = 0
- yes = 1

The positive class represents customers who subscribed
to a term deposit.

## Feature Exclusion and Data Leakage

The system is designed to support customer prioritization
before a marketing contact takes place.

The duration feature is excluded because the duration of
a call is not available before the call occurs.

Contact, day, month, and campaign are conservatively
excluded because their recorded values may describe
the current or completed marketing interaction.

These exclusions support the intended pre-contact
decision scenario.

## Special Values

### pdays

A value of -1 indicates that the customer was not
previously contacted in an earlier campaign.

This value is retained in the current preprocessing
pipeline and is not treated as an ordinary missing value.

### Unknown Categories

Some categorical features contain the value "unknown".

These values are retained as separate categories
rather than automatically deleting affected records.

## Missing Values and Duplicates

The initial dataset inspection identified:

- Missing values represented as NaN: 0
- Duplicate records: 0

## Class Distribution

| Class | Records | Percentage |
|---|---:|---:|
| No | 4,000 | 88.48% |
| Yes | 521 | 11.52% |
| Total | 4,521 | 100% |

The dataset is imbalanced. Accuracy alone is therefore
insufficient for evaluating classification performance.

## Dataset Split

A stratified 80/20 split was performed using
random_state=42.

| Subset | Total | No | Yes |
|---|---:|---:|---:|
| Training | 3,616 | 3,199 | 417 |
| Testing | 905 | 801 | 104 |

Five-fold stratified cross-validation is performed
on the training subset.

The test subset is reserved for final evaluation.

## Preprocessing

Numerical features:

- Median imputation
- StandardScaler when required by the model

Categorical features:

- Constant imputation using "unknown"
- One-hot encoding
- Unknown categories handled during transformation

All learned preprocessing transformations are fitted
inside the training folds.

## Limitations

- The dataset is imbalanced.
- Historical marketing outcomes may not represent
  future customer behavior.
- Some categorical values are unknown.
- The pdays sentinel value may influence distance-based
  models.
- Demographic features may introduce fairness concerns.
- Classification scores should not be interpreted as
  calibrated probabilities without further validation.
- The system supports marketing decisions but does not
  guarantee customer subscription.
