# Class Imbalance and Data Leakage in Music–Mental Health Classification

**Undergraduate research project · CSE427: Machine Learning · BRAC University**

**Authors:** Eshtiak Ahmad Badhon, Nahin Warida, and Samarpita Paul Deeptisree

## Research overview

This study investigates how class imbalance and improper resampling affect the reliability of machine learning classifiers trained on self-reported music-listening and mental-health survey data. Rather than optimizing accuracy alone, the experiments examine whether models can recognize rare outcomes and how evaluation can become misleading when synthetic samples contaminate the train–test split.

The target is the respondent's **perceived effect of music on mental well-being**, categorized as **Improve**, **No effect**, or **Worsen**. The task is not diagnosis, a causal analysis of music's effects, or a clinical recommendation system.

## Research questions

1. Can conventional classifiers identify rare negative outcomes when most survey respondents report positive effects?
2. How does training-only SMOTE change the trade-off between overall accuracy and minority-class recognition?
3. How misleading can evaluation become when oversampling is performed before the train–test split?

## Dataset and preprocessing

- **Source:** [Music & Mental Health Survey Results (Kaggle)](https://www.kaggle.com/datasets/catherinerasgaitis/mxmh-survey-results)
- **Samples:** 723 survey responses after preprocessing, as reported in the original study.
- **Predictors:** Age, music-listening behavior, favorite genres, and listening-frequency features, among other retained variables.
- **Preprocessing:** Inspection of missing values and outliers, exclusion of unsuitable fields, categorical encoding, and numerical standardization.
- **Target imbalance:** Approximately 74.5% of respondents were in the Improve class, while only 17 responses (approximately 2.4%) were in the Worsen class.

## Experimental design

Four classifiers were benchmarked: Logistic Regression, Random Forest, Gradient Boosting, and XGBoost. The reported experiments used an 80:20 train–test split and compared three resampling protocols.

| Scenario | Resampling | Evaluation interpretation |
| --- | --- | --- |
| 1. Baseline | None | Performance under the natural class imbalance |
| 2. Training-only SMOTE | Applied after splitting, to training data only | Intended leakage-aware estimate on the original test distribution |
| 3. Pre-split SMOTE | Applied to the entire dataset before splitting | Intentionally invalid comparison illustrating a methodological pitfall |

In the leakage-aware protocol, the test set should be held out before fitting preprocessing transformations or resampling.

Evaluation emphasizes **macro-F1**, **per-class recall**, and **confusion matrices**, alongside accuracy.

## Results

### 1. Original imbalanced dataset

| Model | Accuracy | Macro-F1 | Worsen recall |
| --- | ---: | ---: | ---: |
| Random Forest | **0.7448** | 0.3027 | 0.00 |
| Gradient Boosting | 0.7379 | **0.3567** | 0.00 |
| XGBoost | 0.7172 | 0.3357 | 0.00 |
| Logistic Regression | 0.7103 | 0.3201 | 0.00 |

Despite apparently reasonable accuracy, every classifier failed to correctly identify any Worsen cases. Random Forest's 74.48% accuracy equals the accuracy of always predicting Improve on the reported test set (108 of 145 samples).

### 2. Training-only SMOTE

| Model | Accuracy | Macro-F1 | Worsen recall |
| --- | ---: | ---: | ---: |
| Gradient Boosting | **0.7172** | **0.5203** | **0.33** |
| Logistic Regression | 0.6759 | 0.4270 | 0.33 |
| XGBoost | 0.7034 | 0.3590 | 0.00 |
| Random Forest | 0.6897 | 0.3348 | 0.00 |

Gradient Boosting achieved the highest reported macro-F1. Relative to its own baseline, macro-F1 increased by 16.36 percentage points (45.8% relative), while accuracy fell by 2.07 percentage points. It identified one of the three Worsen cases in the test set instead of none.

### 3. Pre-split SMOTE — invalid generalization estimates

| Model | Accuracy | Macro-F1 |
| --- | ---: | ---: |
| Random Forest | 0.9099 | 0.9091 |
| XGBoost | 0.8975 | 0.8968 |
| Gradient Boosting | 0.8975 | 0.8964 |

These apparently superior scores must **not** be interpreted as generalization performance. Resampling before splitting allows information from real and related synthetic samples to cross the split and changes the test-set class distribution. These results are retained solely as a methodological demonstration.

*All results above are reproduced from Tables I–III of the original project report; they have not been independently rerun as part of this documentation revision.*

## Key research insights

- **Accuracy can conceal systematic failure.** The majority class dominated the baseline results, and accuracy alone failed to expose the complete lack of recognition of negative outcomes.
- **Resampling creates a metric trade-off.** Training-only SMOTE improved macro-F1 and rare-class recognition for Gradient Boosting, even though overall accuracy declined slightly.
- **Validation design matters more than impressive scores.** Pre-split SMOTE produced macro-F1 values near 0.90, but contamination and the altered evaluation distribution make those scores unsuitable as evidence of model reliability.
- **Data quality limits model performance.** Only 17 genuine negative-outcome samples were available. Synthetic oversampling cannot replace the diversity of new observations; subjective and potentially noisy labels further limit what can be inferred.

## Limitations and future directions

- Small, self-reported, highly imbalanced survey dataset; only three genuine Worsen cases in the reported test split. Minority recall is therefore highly uncertain.
- A single reported split does not establish performance stability. Repeat stratified cross-validation with all transformations and resampling confined to each training fold; report metric distributions and uncertainty.
- Compare against a majority-class dummy baseline, class weighting, and categorical-aware oversampling such as SMOTENC where appropriate. Ordinary interpolation of one-hot or ordinal features can produce implausible synthetic values.
- Investigate whether the results persist with additional independent participants and more informative inputs.
- Associations and predictions from a cross-sectional survey cannot establish a causal effect of music on mental health. The results are exploratory and not suitable for clinical deployment.

## Repository organization

The three notebooks correspond to the three experimental conditions. The recommended repository layout is:

```text
music-mental-health-class-imbalance/
├── README.md
├── requirements.txt
├── notebooks/
│   ├── 01_baseline.ipynb
│   ├── 02_smote_train_only.ipynb
│   └── 03_smote_before_split_leakage_demo.ipynb
├── data/
│   └── README.md
├── results/
│   ├── figures/
│   │   └── eda/
│   └── metrics.csv
└── report/
    └── final_report.pdf
```

## Reproducing the study

1. Obtain the original dataset from the Kaggle source and save `mxmh_survey_results.csv` inside `data/`.
2. Install dependencies using `pip install -r requirements.txt` once the environment requirements have been recorded.
3. Open the notebooks in Jupyter or Google Colab, update the input path if necessary, and run the cells in order. Begin with the baseline, then the training-only SMOTE experiment.
4. Run the pre-split SMOTE notebook only to examine the invalid evaluation protocol, not to select a final model.

The original notebooks should be checked for consistent random seeds, split indices, train-fitted preprocessing, model parameters, and dependency versions before claiming full reproducibility.

## Project report and contributions

Original report: *Machine Learning Analysis of Music's Impact on Mental Health Trends* (CSE427 undergraduate group project, BRAC University).

<!-- Before publication: link report/final_report.pdf once uploaded, and replace this comment with a truthful description of Samarpita's individual contributions, agreed with the coauthors. Confirm permission to publish the collaborative notebooks and report. -->

**References:** See the original report for the literature review. For the methodological issue of pre-split resampling, see [imbalanced-learn: Common pitfalls and recommended practices](https://imbalanced-learn.org/stable/common_pitfalls.html).
