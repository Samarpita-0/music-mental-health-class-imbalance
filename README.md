# Class Imbalance and Data Leakage in Music–Mental Health Classification

**Undergraduate group project | CSE427: Machine Learning | BRAC University**

Authors: Eshtiak Ahmad Badhon, Nahin Warida, and Samarpita Paul Deeptisree

## Overview

This project investigates how class imbalance and resampling affect machine learning performance when predicting the perceived effects of music on mental well-being.

The main objectives are to:
- Investigate model performance on underrepresented classes.
- Examine the effectiveness of SMOTETomek in handling class imbalance.
- Understand how improper resampling can lead to misleading evaluation results.

## Dataset

- **Source:** [Music & Mental Health Survey Results](https://www.kaggle.com/datasets/catherinerasgaitis/mxmh-survey-results)
- **Samples:** 723 after preprocessing.
- **Features:** Demographic information, music-listening habits, genre preferences, and listening frequencies.
- **Target classes:** Improve, No effect, and Worsen.
- **Class imbalance:** Approximately 74.5% of responses belonged to the Improve class, while only 17 (2.4%) belonged to the Worsen class.

Preprocessing involved handling missing values and outliers, feature selection, categorical encoding, and numerical standardization.

## Methodology

Four classifiers were evaluated:

- Logistic Regression
- Random Forest
- Gradient Boosting
- XGBoost

Three experimental scenarios were compared using an 80:20 train–test split:

| Scenario | Description |
|---|---|
| Baseline | Training on the original imbalanced dataset |
| Training-only SMOTETomek | Resampling only the training data |
| Pre-split SMOTETomek | Resampling before splitting to demonstrate data leakage |

SMOTETomek combines SMOTE-based minority-class oversampling with Tomek Links-based removal of ambiguous samples near class boundaries to address class imbalance.

Models were evaluated using accuracy, macro-F1, per-class recall, and confusion matrices.

## Experimental Results

### Baseline vs. Training-only SMOTETomek

| Model | Baseline Accuracy | Baseline Macro-F1 | SMOTETomek Accuracy | SMOTETomek Macro-F1 |
|---|---:|---:|---:|---:|
| Random Forest | **0.7448** | 0.3027 | 0.6897 | 0.3348 |
| Gradient Boosting | 0.7379 | 0.3567 | **0.7172** | **0.5203** |
| XGBoost | 0.7172 | 0.3357 | 0.7034 | 0.3590 |
| Logistic Regression | 0.7103 | 0.3201 | 0.6759 | 0.4270 |

All baseline models achieved zero recall for the Worsen class. After applying training-only SMOTETomek, Gradient Boosting and Logistic Regression achieved 33% recall for this class.

### Pre-split SMOTETomek (Data Leakage Demonstration)

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| Logistic Regression | 0.8447 | 0.8406 |
| Random Forest | 0.9099 | 0.9091 |
| XGBoost | 0.8975 | 0.8968 |
| Gradient Boosting | 0.8975 | 0.8964 |

These results are not valid estimates of generalization performance because oversampling before splitting can introduce data leakage and alter the test-set distribution.

## Visual Comparison of Model Performance

| Experimental Scenario | Test Accuracy | Macro Precision, Recall and F1 |
|---|---|---|
| Baseline | ![Baseline accuracy](results/figures/model_comparison/01_accuracy.png) | ![Baseline macro metrics](results/figures/model_comparison/01_pre_rec_f1.png) |
| Training-only SMOTETomek | ![Training-only accuracy](results/figures/model_comparison/02_accuracy.png) | ![Training-only macro metrics](results/figures/model_comparison/02_pre_rec_f1.png) |
| Pre-split SMOTETomek (Invalid) | ![Pre-split accuracy](results/figures/model_comparison/03_accuracy.png) | ![Pre-split macro metrics](results/figures/model_comparison/03_pre_rec_f1.png) |

**Note:** The pre-split SMOTETomek results illustrate how data leakage and an altered test distribution can produce misleadingly high performance scores.

[View complete experimental metrics](results/metrics.csv)

## Key Findings

- Random Forest achieved 74.48% baseline accuracy but failed to identify any Worsen instances, showing that high accuracy can hide minority-class prediction failures.
- Training-only SMOTETomek improved Gradient Boosting's macro-F1 from 0.3567 to 0.5203, despite a slight decrease in accuracy.
- Pre-split SMOTETomek produced substantially inflated performance estimates, highlighting the importance of proper experimental design.
- The limited number of genuine minority-class samples restricted reliable learning, even after oversampling.

## Limitations and Future Work

- Small, imbalanced dataset with subjective, self-reported labels.
- Only three Worsen instances in the original test set, making minority-class recall uncertain.
- Resampling was performed before cross-validation, potentially inflating validation scores.
- Future experiments should apply resampling independently within each training fold.
- Further evaluation using stratified cross-validation and alternative resampling methods might help assess model stability.

The study predicts perceived outcomes rather than establishing a causal relationship between music and mental health.

## Repository Structure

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
│   │   ├── eda/
│   │   └── model_comparison/
│   └── metrics.csv
└── report/
    └── final_report.pdf
```

## Reproducing the Experiments

1. Download the dataset from the original Kaggle source.
2. Open the notebooks in Google Colab.
3. Upload `mxmh_survey_results.csv` to the Colab session.
4. Run the notebook cells sequentially.

The original experiments were conducted in Google Colab, with the
environment and dataset paths configured accordingly. The required
Python libraries are listed in `requirements.txt`.

## Report and Collaboration

**Original report:** [Machine Learning Analysis of Music's Impact on Mental Health Trends](report/final_report.pdf)

This project was conducted collaboratively by three team members, with shared contributions to problem formulation, literature review, methodology, implementation, experimental analysis, and report preparation.
