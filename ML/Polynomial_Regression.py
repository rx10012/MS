import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt 
from sklearn.linear_model import LinearRegression 
from sklearn.preprocessing import PolynomialFeatures 
from sklearn.model_selection import train_test_split 
from sklearn.metrics import r2_score 
# Load dataset 
data = pd.read_csv('D:\\Teaching Material\\Machine 
Learning\\Assignment 6 Polynomial 
Regression\\salary_positions.csv') 
X = data[['Level']].values 
y = data['Salary'].values 
# Split dataset 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, 
random_state=42) 
# Polynomial features (degree 4) 
poly = PolynomialFeatures(degree=4) 
X_train_poly = poly.fit_transform(X_train) 
X_test_poly = poly.transform(X_test) 
# Train model 
model = LinearRegression() 
model.fit(X_train_poly, y_train) 
# Predict on test and all data 
y_test_pred = model.predict(X_test_poly) 
y_all_pred = model.predict(poly.transform(X)) 
# Evaluation 
print("R² Score:", r2_score(y_test, y_test_pred)) 
# Predict for Level 11 and 12 
salary_11 = model.predict(poly.transform([[11]]))[0] 
salary_12 = model.predict(poly.transform([[12]]))[0] 
print("Predicted Salary for Level 11:", round(salary_11, 2)) 
print("Predicted Salary for Level 12:", round(salary_12, 2)) 
# Plot without smoothing 
plt.scatter(X, y, color='blue', label='Actual Salaries') 
plt.plot(X, y_all_pred, color='red', marker='o', label='Predicted Curve 
(No Smoothing)') 
plt.title('Polynomial Regression (No Smoothing)') 
plt.xlabel('Position Level') 
plt.ylabel('Salary') 
plt.legend() 
plt.grid(True) 
plt.show()