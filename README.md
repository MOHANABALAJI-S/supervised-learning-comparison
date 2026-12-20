# Supervised Learning: Comparative Study of Five Algorithms

## 📌 Project Overview

This project presents a comparative study of five supervised machine learning algorithms using the **Adult Census Income Dataset** from the UCI Machine Learning Repository.

The primary objective is to train, evaluate, and compare five different classification algorithms on the same real-world dataset to understand their performance, strengths, and limitations.

The models predict whether an individual's annual income exceeds $50,000 based on demographic and employment-related information.

## 🎯 Objectives

- Implement five different supervised machine learning algorithms.
- Perform consistent preprocessing on the dataset.
- Use the same training and testing datasets for all models.
- Evaluate models using multiple classification metrics.
- Compare model performance using tables and visualizations.
- Identify the best and worst-performing algorithms.

## 📂 Dataset Information

**Dataset:** Adult Census Income Dataset

**Source:** UCI Machine Learning Repository

**Task:** Binary Classification

**Dataset Size:** 48,842 records

**Features:** 14 input features

**Target Variable:** Income

| Class | Description | Distribution |
|---|---|---:|
| 0 | Income <= $50K | 76.07% |
| 1 | Income > $50K | 23.93% |

The dataset contains both numerical and categorical features, missing values, and an imbalanced target distribution.

Dataset links:
- [UCI Adult Dataset](https://archive.ics.uci.edu/dataset/2/adult)
- [OpenML Adult Dataset](https://www.openml.org/search?type=data&sort=runs&id=1590)

## 🤖 Algorithms Implemented

The following five supervised learning algorithms were implemented using Scikit-learn.

1. **Logistic Regression:** A linear classification algorithm used as a baseline model.
2. **Decision Tree:** A tree-based algorithm that learns decision rules from the dataset.
3. **Random Forest:** An ensemble algorithm that combines multiple decision trees to improve prediction performance.
4. **K-Nearest Neighbors (KNN):** A distance-based algorithm that classifies samples based on their nearest neighbors.
5. **Support Vector Machine (SVM):** A classification algorithm that identifies an optimal decision boundary between classes using an RBF kernel.

## ⚙️ Data Preprocessing

The following preprocessing techniques were applied consistently across all five models:

- Missing numerical values were handled using median imputation.
- Missing categorical values were handled using most-frequent imputation.
- Categorical features were converted into numerical representations using One-Hot Encoding.
- Numerical features were standardized using StandardScaler.
- A single training and testing split was used for all models.

**Train-Test Split:**
- Training data: 80%
- Testing data: 20%
- Random State: 42
- Stratified sampling was used to preserve class distribution.

Scikit-learn Pipelines and ColumnTransformer were used to ensure consistent preprocessing and prevent data leakage.

## 📊 Evaluation Metrics

The models were evaluated using five classification metrics:

| Metric | Purpose |
|---|---|
| Accuracy | Overall percentage of correct predictions |
| Precision | Correct positive predictions among predicted positives |
| Recall | Correct positive predictions among actual positives |
| F1-score | Harmonic mean of precision and recall |
| ROC-AUC | Ability to distinguish between the two classes |

**Primary Ranking Metric: F1-score**

F1-score was selected as the primary comparison metric because the dataset contains imbalanced classes.

## 🏆 Model Performance Comparison

All five algorithms were trained and evaluated using the same test dataset.

| Rank | Algorithm | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Random Forest | 0.8128 | 0.5722 | 0.8623 | **0.6879** | 0.9155 |
| 2 | Support Vector Machine | 0.8032 | 0.5571 | 0.8657 | 0.6779 | 0.9041 |
| 3 | Logistic Regression | 0.8072 | 0.5651 | 0.8443 | 0.6771 | 0.9044 |
| 4 | Decision Tree | 0.8027 | 0.5568 | 0.8610 | 0.6763 | 0.8944 |
| 5 | K-Nearest Neighbors | **0.8388** | **0.6844** | 0.6056 | 0.6426 | 0.8746 |

### Model Comparison Chart

The following chart is generated automatically after running the training script:

`outputs/model_comparison.png`

### Confusion Matrices

Confusion matrices for all five algorithms are available in:

`outputs/confusion_matrices.png`

### Detailed Classification Reports

The classification reports are saved in:

`outputs/classification_report.txt`

## 🔍 Performance Analysis

### Best Performing Model: Random Forest

Random Forest achieved the highest F1-score of **0.6879** and ROC-AUC of **0.9155**.

Possible reasons for its performance:

- It combines predictions from multiple decision trees.
- It can identify non-linear relationships between input features and income.
- It captures interactions between numerical and categorical variables.
- Ensemble learning helps reduce the variance of individual decision trees.

Its recall of 0.8623 indicates that it successfully identifies a large proportion of individuals belonging to the higher-income class.

Therefore, Random Forest performed best according to the selected F1-score metric.

### Lowest Performing Model: K-Nearest Neighbors

KNN achieved the lowest F1-score of **0.6426**, despite obtaining the highest accuracy of **0.8388**.

Possible reasons for its performance:

- One-Hot Encoding creates a high-dimensional feature space.
- Distance calculations become less effective when many categorical dimensions are present.
- The majority class can influence nearest-neighbor predictions.
- KNN may struggle to capture complex relationships in high-dimensional data.

Its recall of 0.6056 is lower than the other models, indicating that it missed a larger proportion of actual higher-income cases.

However, KNN achieved the highest precision of 0.6844, showing that its positive predictions were comparatively reliable.

### Comparison of Other Models

**Support Vector Machine:** Achieved an F1-score of 0.6779 and the highest recall of 0.8657. Its RBF kernel helps identify non-linear decision boundaries.

**Logistic Regression:** Achieved an F1-score of 0.6771. It provides a useful linear baseline and performs reasonably well despite the complexity of the dataset.

**Decision Tree:** Achieved an F1-score of 0.6763. It can model non-linear relationships but may be sensitive to training data and tree configuration.

### Overall Observation

The experiment demonstrates that accuracy alone does not always identify the best classification model.

KNN achieved the highest accuracy, but Random Forest achieved the highest F1-score.

This highlights the importance of selecting evaluation metrics based on the characteristics of the dataset and the problem being solved.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- SciPy

## 📁 Project Structure

```text
supervised-learning-comparison/
│
├── src/
│   └── train.py
│
├── notebooks/
│   └── README.md
│
├── outputs/
│   ├── model_comparison.csv
│   ├── model_comparison.png
│   ├── confusion_matrices.png
│   └── classification_report.txt
│
├── README.md
├── requirements.txt
├── .gitignore
└── LICENSE
```

## 🚀 Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/MOHANABALAJI-S/supervised-learning-comparison.git
```

### 2. Navigate to the project directory

```bash
cd supervised-learning-comparison
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment

Windows:

```powershell
.venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the training script

```bash
python src/train.py
```

The dataset will be downloaded automatically through OpenML on the first execution.

After training, the comparison results, classification reports, and visualizations will be generated inside the `outputs` directory.

## 📌 Conclusion

This comparative study evaluated five supervised machine learning algorithms using a real-world census income dataset.

Among the five algorithms, Random Forest achieved the highest F1-score of **0.6879**, while K-Nearest Neighbors achieved the highest accuracy of **0.8388** but the lowest F1-score of **0.6426**.

The experiment demonstrates that different machine learning algorithms perform differently depending on dataset characteristics, feature representations, and evaluation metrics.

It also provides practical experience in data preprocessing, model training, evaluation, and comparative analysis.

## ⚠️ Limitations

- The experiment uses a single train-test split.
- Model performance depends on the selected hyperparameters.
- Further improvement could be explored through cross-validation and hyperparameter tuning.
- Census data may reflect historical social biases and should not be used for consequential individual decisions.

## 📚 References

1. [UCI Machine Learning Repository](https://archive.ics.uci.edu/)
2. [Scikit-learn — Supervised Learning](https://scikit-learn.org/stable/supervised_learning.html)
3. [Scikit-learn — Model Evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html)
4. [OpenML Adult Dataset](https://www.openml.org/search?type=data&sort=runs&id=1590)

---

**Project:** ML-2 — Supervised Learning  
**Task:** Comparative Study of Five Supervised Algorithms  
**Status:** Completed
