# Insurance Charges Prediction using Multiple Linear Regression

## Objective

The objective of this project is to develop a Multiple Linear Regression model that predicts medical insurance charges based on different personal and health-related factors. The project includes data understanding, preprocessing, model development, model evaluation, and interpretation of the results.

Made by:
Name: Utkrisht Srivastava
Registration Number: 23MIP10139
Application Number: IN26012359

## Dataset Link

Medical Cost Personal Dataset (Kaggle)

https://www.kaggle.com/datasets/mirichoi0218/insurance

Dataset File Used:
- insurance.csv

Note:
The dataset is not included in this repository. It can be downloaded from the above Kaggle link.

---

## Libraries Used

The following Python libraries were used in this project:

- pandas
- numpy
- matplotlib
- scikit-learn

Modules from scikit-learn:

- train_test_split
- LabelEncoder
- LinearRegression
- mean_absolute_error
- mean_squared_error
- r2_score

---

## Methodology

The project was completed in the following stages:

### 1. Data Understanding

- Loaded the insurance dataset.
- Displayed the first five records.
- Checked dataset dimensions.
- Examined dataset information.
- Checked for missing values.
- Identified numerical features.
- Identified categorical features.
- Selected the target variable.

### 2. Data Preprocessing

- Verified missing values.
- Encoded categorical variables:
  - Sex
  - Smoker
  - Region
- Created feature matrix (X).
- Created target variable (y).
- Split the dataset into:
  - 80% Training Data
  - 20% Testing Data

### 3. Model Development

- Built a Multiple Linear Regression model.
- Trained the model using the training dataset.
- Predicted insurance charges using the testing dataset.
- Compared actual and predicted values.

### 4. Model Evaluation

The model was evaluated using:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- R² Score

A scatter plot of Actual vs Predicted Insurance Charges was also generated.

---

## Results

Model Performance:

- Mean Absolute Error (MAE): 4186.51
- Mean Squared Error (MSE): 33635210.43
- R² Score: 0.7833

Observations:

1. The model predicts insurance charges reasonably well using the selected features.

2. The R² Score indicates that the model explains a significant portion of the variation in insurance charges.

3. Some prediction errors exist because real-world insurance costs are influenced by additional factors that are not included in the dataset.

---

## Conclusion

A Multiple Linear Regression model was successfully developed to predict medical insurance charges using age, sex, BMI, number of children, smoking status, and region. The model achieved an R² Score of approximately 0.78, indicating good predictive performance. Among all the features, smoking status, age, and BMI had the greatest influence on insurance charges. The model produced predictions that were reasonably close to the actual values for most observations. However, Linear Regression assumes a linear relationship between the input features and the target variable. Since insurance charges can also be affected by complex and non-linear relationships, more advanced machine learning models may provide improved prediction accuracy.

---

## Project Structure

```
Assignment-1/
│
├── Assignment-1.py
├── README.md
└── insurance.csv (Not uploaded to GitHub)
```





