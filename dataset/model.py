# Author: Geofrey Barasa

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# ============================
# 1. Load Dataset
# ============================
df = pd.read_csv("USA Housing Dataset.csv")  # Replace with your CSV file name

# ============================
# 2. Data Preparation
# ============================
# Derive the age of each house
current_year = 2015  # approximate from dataset year
df['age'] = current_year - df['yr_built']

# Select relevant features
data = df[['sqft_living', 'bedrooms', 'age', 'price']].dropna()

# Independent (X) and dependent (y) variables
X = data[['sqft_living', 'bedrooms', 'age']]
y = data['price']

# Split data into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ============================
# 3. Train Linear Regression Model
# ============================
model = LinearRegression()
model.fit(X_train, y_train)

# ============================
# 4. Model Evaluation
# ============================
y_pred = model.predict(X_test)

print("Intercept:", model.intercept_)
print("Coefficients:", model.coef_)
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R² Score:", r2_score(y_test, y_pred))

# ============================
# 5. Visualization
# ============================
plt.figure(figsize=(6,4))
plt.scatter(data['sqft_living'], data['price'], color='blue', alpha=0.5)
plt.title("House Price vs Size")
plt.xlabel("Living Area (sqft)")
plt.ylabel("Price")
plt.show()

plt.figure(figsize=(6,4))
plt.scatter(data['age'], data['price'], color='green', alpha=0.5)
plt.title("House Price vs Age")
plt.xlabel("Age of House")
plt.ylabel("Price")
plt.show()

# ============================
# 6. Predict New Data
# ============================
# Example: predict price for a new house
new_house = pd.DataFrame({
    'sqft_living': [2500],
    'bedrooms': [4],
    'age': [10]
})
predicted_price = model.predict(new_house)
print("\nPredicted Selling Price for New House:", predicted_price[0])
