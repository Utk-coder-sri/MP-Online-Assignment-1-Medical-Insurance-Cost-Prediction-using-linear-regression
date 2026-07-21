# Multiple Linear Regression

#=================================================
# Task-1: Data Understanding
#=================================================
# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

print("\n==============================")
print("Task 1 : Data Understanding")
print("==============================")

# Load Dataset
df = pd.read_csv("insurance Kaggle datasets.csv")

print("Dataset Loaded Successfully!\n")

# Display first five records
print("First Five Records:")
print(df.head())

# Display dataset shape
print("\nDataset Shape:")
print(df.shape)

# Dataset information
print("\nDataset Information:")
df.info()

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Numerical features
print("\nNumerical Features:")
print(df.select_dtypes(include=['int64', 'float64']).columns.tolist())

# Categorical features
print("\nCategorical Features:")
categorical_columns = df.select_dtypes(include=['str']).columns.tolist()
print(categorical_columns)

# Target Variable
print("\nTarget Variable:")
print("charges")

# ============================================
# Task 2 : Data Preprocessing
# ============================================

print("\n==============================")
print("Task 2 : Data Preprocessing")
print("==============================")

# Encode Categorical Variables

label_encoder = LabelEncoder()

sex_encoder = LabelEncoder()
smoker_encoder = LabelEncoder()
region_encoder = LabelEncoder()

df["sex"] = sex_encoder.fit_transform(df["sex"])
df["smoker"] = smoker_encoder.fit_transform(df["smoker"])
df["region"] = region_encoder.fit_transform(df["region"])

print("\nCategorical variables encoded successfully!\n")

print(df.head())

# Separate Features (X) and Target Variable (y)
X = df.drop("charges", axis=1)

y = df["charges"]

print("\nFeatures (X)")
print(X.head())

print("\nTarget Variable (y)")
print(y.head())

# Split the Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nDataset Split Successfully!")

print("\nTraining Data Shape")
print(X_train.shape)

print("\nTesting Data Shape")
print(X_test.shape)

# ============================================
# Task 3 : Model Development
# ============================================

print("\n==============================")
print("Task 3 : Model Development")
print("==============================")

# Create Multiple Linear Regression Model

model = LinearRegression()

# Train the Model

model.fit(X_train, y_train)

print("\nModel Trained Successfully!")

# Predict Charges for Test Data

y_pred = model.predict(X_test)

print("\nPredicted Charges (First 10 Values):")

for i in range(min(10, len(y_pred))):
    print(f"Prediction {i+1}: {y_pred[i]:.2f}")
    
print("\n======================================")
print("Actual Charges vs Predicted Charges")
print("======================================")

comparison = pd.DataFrame({
    "Actual Charges": y_test.values,
    "Predicted Charges": y_pred
})

print(comparison.head(10))

# ============================================
# Task 4 : Model Evaluation
# ============================================

print("\n==============================")
print("Task 4 : Model Evaluation")
print("==============================")

# Calculate Evaluation Metrics

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"\nMean Absolute Error (MAE): {mae:.2f}")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"R² Score: {r2:.4f}")

# --------------------------------------------
# Scatter Plot : Actual vs Predicted
# --------------------------------------------

plt.figure(figsize=(8,6))

plt.scatter(y_test, y_pred, alpha=0.7)

plt.xlabel("Actual Charges")
plt.ylabel("Predicted Charges")
plt.title("Actual vs Predicted Insurance Charges")

# Ideal Prediction Line

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    linewidth=2
)

plt.grid(True)

plt.show()

# --------------------------------------------
# Observations
# --------------------------------------------

print("\n==============================")
print("Observations")
print("==============================")

print("1. The model predicts insurance charges reasonably well using the selected features.")

print("2. The R² Score indicates how well the model explains the variation in insurance charges.")

print("3. Some prediction errors are expected because real-world medical insurance costs depend on many additional factors.")

# ============================================
# Task 5 : Conclusion
# ============================================

print("\n==============================")
print("Task 5 : Conclusion")
print("==============================")

print("""
This project developed a Multiple Linear Regression model to predict
medical insurance charges using age, sex, BMI, number of children,
smoking status, and region. The model achieved an R² Score of 0.7833,
indicating good predictive performance. Among all the features,
smoking status, age, and BMI had the greatest impact on insurance
charges, while region and number of children had a comparatively
smaller effect. The scatter plot showed that most predicted values
were close to the actual values, although some prediction errors were
present. One limitation of Linear Regression is that it assumes a
linear relationship between variables, whereas real-world insurance
charges may depend on more complex and non-linear factors.
""")
