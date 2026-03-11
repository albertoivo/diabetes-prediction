# 🧠 Diabetes Risk Prediction with Multi-Layer Perceptron

A deep learning project that builds a **Multi-Layer Perceptron (MLP)** neural network using **PyTorch** to predict diabetes risk from patient health indicators. The model helps healthcare providers prioritize patients for diagnostic testing based on 21 clinical and lifestyle features.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
- [Notebook Workflow](#notebook-workflow)
- [Key Skills Demonstrated](#key-skills-demonstrated)
- [Results](#results)
- [Technologies Used](#technologies-used)
- [License](#license)

---

## Overview

This project tackles the real-world problem of **binary diabetes classification** — predicting whether a patient is at risk of diabetes based on health and demographic attributes collected by the CDC's Behavioral Risk Factor Surveillance System (BRFSS).

The complete pipeline is implemented in a single Jupyter notebook covering everything from exploratory data analysis through model design, training, evaluation, and iterative improvement.

---

## Dataset

**Source:** [CDC Diabetes Health Indicators](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset)

| Property | Value |
|---|---|
| **Samples** | 50,000 (balanced subset) |
| **Features** | 21 health & lifestyle indicators |
| **Target** | `Diabetes_binary` (0 = No Diabetes, 1 = Diabetes) |
| **Class Balance** | 50 / 50 (down-sampled from ~14% real prevalence) |

### Feature Highlights

| Feature | Type | Significance |
|---|---|---|
| `HighBP` | Binary | Strong risk factor |
| `BMI` | Continuous | Key obesity indicator |
| `GenHlth` | Ordinal (1–5) | Self-reported health |
| `Age` | Ordinal (1–13) | Strong demographic predictor |
| `PhysActivity` | Binary | Protective factor |
| `Income` | Ordinal (1–8) | Socioeconomic indicator |

> A complete data dictionary is available at [`data/data_dictionary.md`](data/data_dictionary.md).

---

## Project Structure

```
diabetes-prediction/
├── data/
│   ├── diabetes_data.csv          # Balanced dataset (50K rows)
│   └── data_dictionary.md         # Feature descriptions & clinical significance
├── diabetes_prediction_mlp.ipynb  # Main project notebook
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

---

## Getting Started

### Prerequisites

- **Python** 3.8+
- **pip** or **conda** package manager
- A CUDA-capable GPU is optional but recommended for faster training

### Installation

1. **Clone the repository**

   ```bash
   git clone git@github.com:albertoivo/diabetes-prediction.git
   cd diabetes-prediction
   ```

2. **Create and activate a virtual environment** (recommended)

   ```bash
   python -m venv .venv
   source .venv/bin/activate   # Linux / macOS
   .venv\Scripts\activate      # Windows
   ```

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

4. **Launch the notebook**

   ```bash
   jupyter notebook diabetes_prediction_mlp.ipynb
   ```

---

## Notebook Workflow

The notebook is organized into **8 sequential steps**:

| Step | Section | Description |
|---|---|---|
| 0 | **Environment Setup** | Import libraries, set random seeds for reproducibility, configure device (CPU / GPU) |
| 1 | **Data Loading & EDA** | Load the dataset, inspect structure, check for missing values, analyze target distribution, visualize feature distributions and correlations |
| 2 | **Data Preprocessing** | Split data (train / validation / test), apply `StandardScaler` normalization, create `DataLoader` batches via PyTorch `TensorDataset` |
| 3 | **Model Design** | Define MLP architecture — choose depth, width, and activation functions using `torch.nn` |
| 4 | **Model Training** | Implement training loop with forward / backward passes, loss computation (`BCELoss` / `CrossEntropyLoss`), and optimizer steps |
| 5 | **Model Evaluation** | Evaluate on held-out test set using accuracy, precision, recall, F1-score, and confusion matrix; analyze loss curves for overfitting / underfitting |
| 6 | **Model Improvements** | Systematic hyperparameter tuning and regularization (dropout, weight decay, learning rate scheduling) to boost performance |
| 7 | **Conclusion** | Interpret results in a healthcare context and provide actionable recommendations |

---

## Key Skills Demonstrated

- **MLP Architecture Design** — selecting appropriate depth, width, and activation functions
- **Data Preprocessing** — train/val/test splitting, feature normalization, and batching with PyTorch DataLoaders
- **Training Loops** — implementing forward/backward passes with gradient-based optimization
- **Evaluation Metrics** — using precision, recall, F1, and confusion matrices suited for clinical applications
- **Diagnosing Fit** — reading loss/accuracy curves to identify overfitting vs. underfitting
- **Iterative Improvement** — hyperparameter tuning and regularization strategies
- **Contextual Interpretation** — translating model performance into real-world healthcare insights

---

## Results

The trained MLP achieves competitive classification performance on the balanced CDC diabetes dataset. Key evaluation outputs include:

- **Accuracy, Precision, Recall, F1-Score** on the test set
- **Training vs. Validation loss curves** for diagnosing model fit
- **Confusion matrix** for error analysis
- **Feature correlation analysis** with the target variable

> Detailed results and visualizations are available inside the notebook.

---

## Technologies Used

| Technology | Purpose |
|---|---|
| [Python](https://www.python.org/) | Core programming language |
| [PyTorch](https://pytorch.org/) | Deep learning framework for building and training the MLP |
| [scikit-learn](https://scikit-learn.org/) | Data splitting, preprocessing (`StandardScaler`), and evaluation metrics |
| [pandas](https://pandas.pydata.org/) | Data loading, manipulation, and exploratory analysis |
| [NumPy](https://numpy.org/) | Numerical computing and array operations |
| [Matplotlib](https://matplotlib.org/) | Data visualization (distributions, loss curves, confusion matrix) |

---

## License

This project is part of the [Udacity](https://www.udacity.com/) Deep Learning Nanodegree curriculum. Please refer to Udacity's terms of service for usage details.
