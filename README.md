# Diabetes Prediction Using Artificial Neural Network (ANN)

An end-to-end binary classification project built with **TensorFlow/Keras** to predict diabetes onset using diagnostic measurements from the Pima Indians Diabetes dataset (`diabetes.csv`). Includes exploratory data analysis (EDA), leakage-free preprocessing, neural network modeling with early stopping, and evaluation visualizations.

---

## 📌 Project Overview
Early detection of diabetes allows timely clinical intervention. In this project, I built a Multi-Layer Perceptron (MLP) Artificial Neural Network to classify patients as **No Diabetes (0)** or **Diabetes (1)** based on 8 medical attributes.

### Key Highlights
- **Data Cleaning:** Identified and replaced medically impossible `0` values (in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI`) with `NaN` prior to imputation.
- **Leakage-Free Preprocessing:** Applied stratified 80/20 train-test splitting *before* fitting `SimpleImputer(strategy="median")` and `StandardScaler()`.
- **Neural Network Architecture:** Two hidden layers with ReLU activations, Dropout regularization, Sigmoid output layer, and `EarlyStopping` to prevent overfitting on a compact tabular dataset.
- **Visual Analytics:** Styled Seaborn/Matplotlib visualizations covering class balance, biomarker averages, bivariate relationships, density shifts, and the confusion matrix.

---

## 📊 Dataset Summary
- **File:** `diabetes.csv`
- **Samples:** 768 patient records
- **Features (8):**
  - `Pregnancies` — Number of times pregnant
  - `Glucose` — Plasma glucose concentration (mg/dL)
  - `BloodPressure` — Diastolic blood pressure (mm Hg)
  - `SkinThickness` — Triceps skin fold thickness (mm)
  - `Insulin` — 2-hour serum insulin (mu U/ml)
  - `BMI` — Body mass index ($\text{weight in kg} / (\text{height in m})^2$)
  - `DiabetesPedigreeFunction` — Genetic likelihood score
  - `Age` — Patient age (years)
- **Target (`Outcome`):** `0` = No Diabetes, `1` = Diabetes

---

## 🛠️ Tech Stack
- **Language:** Python 3
- **Data & Analysis:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Preprocessing & Metrics:** Scikit-learn (`train_test_split`, `SimpleImputer`, `StandardScaler`, `classification_report`, `confusion_matrix`)
- **Deep Learning:** TensorFlow / Keras (`Sequential`, `Dense`, `Dropout`, `EarlyStopping`)

---

## 🧠 Model Architecture

| Layer | Type | Units / Rate | Activation |
| :--- | :--- | :--- | :--- |
| Input / Hidden 1 | `Dense` | 32 | ReLU |
| Regularization 1 | `Dropout` | 0.30 | — |
| Hidden 2 | `Dense` | 16 | ReLU |
| Regularization 2 | `Dropout` | 0.20 | — |
| Output | `Dense` | 1 | Sigmoid |

- **Optimizer:** Adam
- **Loss Function:** Binary Cross-Entropy
- **Callbacks:** `EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)`
- **Batch Size / Max Epochs:** 16 / 150

---

## 📈 Results & Visualizations
*(Update the accuracy and image paths below after saving your notebook plots into an `images/` folder.)*

- **Test Accuracy:** `XX.XX%` *(replace with your final printed score)*

### Key Charts
1. **Class Distribution:** `images/class_distribution.png` — Shows sample balance between non-diabetic and diabetic records.
2. **Average Clinical Biomarkers:** `images/biomarker_means.png` — Compares mean `Glucose`, `Insulin`, and `BloodPressure` across diagnosis outcomes.
3. **Glucose vs. BMI Scatter Plot:** `images/glucose_vs_bmi.png` — Highlights cluster separation between outcomes.
4. **Glucose Density Distribution:** `images/glucose_kde.png` — Illustrates the rightward shift in plasma glucose for positive cases.
5. **Confusion Matrix:** `images/confusion_matrix.png` — Displays true positives, true negatives, false positives, and false negatives on the held-out test set.

---

## 🚀 How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/shaeeeeeem/](https://github.com/shaeeeeeem/)<your-repo-name>.git
   cd <your-repo-name>
