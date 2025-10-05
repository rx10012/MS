import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt 
from sklearn.model_selection import train_test_split 
from sklearn.linear_model import LinearRegression 
from sklearn.preprocessing import OneHotEncoder 
from sklearn.compose import ColumnTransformer 
from sklearn.metrics import r2_score 
# Step 1: Load the dataset 
dataset = pd.read_csv("D:/Teaching Material/Machine 
Learning/Assignment 5/50_Startups.csv") 
print(dataset.head()) 
# Step 2: Separate features (X) and target (y) 
X = dataset.iloc[:, :-1].values   # All columns except the last 
y = dataset.iloc[:, -1].values    # Only the last column (Profit) 
# Step 3: Encode categorical data (State column) 
ct = ColumnTransformer( 
transformers=[('encoder', OneHotEncoder(), [3])],  # Column 3 is 
'State' 
remainder='passthrough' 
) 
X = np.array(ct.fit_transform(X))  # Convert to NumPy array after 
encoding 
# Step 4: Split the dataset into training and testing sets 
X_train, X_test, y_train, y_test = train_test_split( 
X, y, test_size=0.2, random_state=42 
) 
# Step 5: Train the Multiple Linear Regression model 
regressor = LinearRegression() 
regressor.fit(X_train, y_train) 
# Step 6: Predict the results on the test set 
y_pred = regressor.predict(X_test) 
# Step 7: Compare predicted and actual values 
comparison_df = pd.DataFrame({ 
'Actual Profit': y_test, 
'Predicted Profit': y_pred 
}) 
print(comparison_df) 
#Step 8: Evaluate model performance using R² score 
print("\nR² Score:", r2_score(y_test, y_pred)) 
# Optional: Plot predicted vs actual 
plt.scatter(y_test, y_pred, color='blue', alpha=0.6) 
plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], 
color='red') 
plt.xlabel('Actual Profit') 
plt.ylabel('Predicted Profit') 
plt.title('Actual vs Predicted Profit') 
plt.grid(True) 
plt.tight_layout() 
plt.show()