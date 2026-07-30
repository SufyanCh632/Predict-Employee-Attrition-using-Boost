# Predict-Employee-Attrition-using-Boost

## 📌 Project Overview

This project predicts whether an employee is likely to leave a company using the **XGBoost Classification Algorithm**. The dataset is preprocessed by removing unnecessary columns, encoding categorical variables, and training an XGBoost model to classify employee attrition.

The model is evaluated using **Accuracy Score**, **Confusion Matrix**, and **Classification Report**, with the confusion matrix visualized using Seaborn.

---

## 📂 Dataset

**Dataset Name:** `Attrition.csv`

The dataset should contain employee-related information such as:

- Age
- Business Travel
- Department
- Education
- Gender
- Job Role
- Monthly Income
- Years at Company
- Job Satisfaction
- Work-Life Balance
- Attrition (Target Variable)

---

## 🚀 Features

- Load employee attrition dataset
- Remove unnecessary columns
- Encode categorical variables using Label Encoding
- Split dataset into training and testing sets
- Train an XGBoost Classifier
- Predict employee attrition
- Evaluate model performance
- Display Confusion Matrix
- Generate Classification Report
- Visualize prediction results

---

## 🛠 Technologies Used

- Python
- Pandas
- NumPy
- XGBoost
- Scikit-learn
- Matplotlib
- Seaborn

---

## 📦 Required Libraries

Install the required packages before running the project.

```bash
pip install pandas numpy xgboost scikit-learn matplotlib seaborn
```

---

## 📁 Project Structure

```
Employee-Attrition-Prediction/
│
├── Attrition.csv
├── employee_attrition_prediction.py
├── README.md
└── requirements.txt
```

---

## ⚙️ Workflow

1. Import required libraries.
2. Load the employee dataset.
3. Remove irrelevant columns.
4. Encode categorical variables.
5. Split data into training and testing sets.
6. Train the XGBoost classifier.
7. Predict employee attrition.
8. Evaluate model performance.
9. Display confusion matrix.
10. Visualize results.

---

## 📊 Model Evaluation

The model is evaluated using:

- ✅ Accuracy Score
- ✅ Confusion Matrix
- ✅ Precision
- ✅ Recall
- ✅ F1-Score

Example Output:

```
Model Accuracy: 89.46%

Classification Report:
              precision    recall    f1-score

Stayed          0.91       0.96       0.93
Left            0.76       0.58       0.66

Confusion Matrix:
[[233  10]
 [ 24  27]]
```

*(Results may vary depending on the dataset and random seed.)*

---

## 📈 Visualization

The project generates a heatmap of the confusion matrix using Seaborn to compare:

- Actual Employee Status
- Predicted Employee Status

Blue color intensity represents the number of predictions.

---

## 🎯 Machine Learning Algorithm

### XGBoost Classifier

XGBoost (Extreme Gradient Boosting) is a powerful ensemble learning algorithm that provides:

- High prediction accuracy
- Fast training
- Regularization to reduce overfitting
- Excellent performance on structured/tabular datasets
- Built-in handling of missing values

---

## 💡 Future Improvements

- Hyperparameter tuning using GridSearchCV or RandomizedSearchCV
- Feature importance visualization
- Cross-validation
- ROC Curve and AUC Score
- SHAP explainability for feature interpretation
- Handle class imbalance using SMOTE
- Save trained model using Joblib or Pickle
- Build a web application using Flask or Streamlit

---

## 📚 Learning Outcomes

This project demonstrates:

- Data preprocessing
- Label Encoding
- Feature selection
- Classification using XGBoost
- Model evaluation
- Confusion matrix visualization
- Employee attrition prediction

---

## 👨‍💻 Author

**Muhammad Suffiyan Rafi**

GitHub: https://github.com/SufyanCh632

---

## 📜 License

This project is intended for educational and learning purposes. Feel free to use and modify it for your own projects.
