import pandas as pd 
import matplotlib.pyplot as plt 
from sklearn.linear_model import LinearRegression 
from sklearn.model_selection import train_test_split 
from sklearn.metrics import r2_score 
# 1. Manually creating the dataset 
data = { 
'Area': [1000, 1500, 1800, 2400, 3000, 3500], 
'Price': [150000, 200000, 230000, 300000, 360000, 400000] 
} 
df = pd.DataFrame(data) 
# 2. Define features and target 
X = df[['Area']] 
y = df['Price'] 
# 3. Split the data into training and testing sets 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, 
random_state=42) 
# 4. Train the linear regression model 
model = LinearRegression() 
model.fit(X_train, y_train) 
# 5. Predict price for 2000 sq. ft. 
predicted_price = model.predict(pd.DataFrame([[2000]], 
columns=['Area'])) 
print("Predicted Price for 2000 sq. ft.:", predicted_price[0]) 
# 6. Predict on the test set and compute R² 
y_pred = model.predict(X_test) 
r2 = r2_score(y_test, y_pred) 
print("R-squared (R²) Score:", r2) 
# 7. Plot the training data, regression line, and test data 
plt.scatter(X_train, y_train, color='blue', label='Training Data') 
plt.scatter(X_test, y_test, color='green', label='Test Data') 
plt.plot(X, model.predict(X), color='red', label='Regression Line') 
plt.xlabel('Area (sq. ft.)') 
plt.ylabel('Price') 
plt.title('House Price vs Area') 
plt.legend() 
plt.grid(True) 
plt.show() 