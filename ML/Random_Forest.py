from sklearn.datasets import load_iris 
from sklearn.model_selection import train_test_split 
from sklearn.ensemble import RandomForestClassifier 
from sklearn.metrics import accuracy_score, confusion_matrix 
# 1. Load dataset 
iris = load_iris() 
X = iris.data 
y = iris.target 
# 2. Split dataset 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, 
random_state=42) 
# 3. Train Random Forest model 
model = RandomForestClassifier(n_estimators=100, 
random_state=42) 
model.fit(X_train, y_train) 
# 4. Predictions 
y_pred = model.predict(X_test) 
# 5. Accuracy 
print("Accuracy:", accuracy_score(y_test, y_pred)) 
# 6. Confusion Matrix 
cm = confusion_matrix(y_test, y_pred) 
print("\nConfusion Matrix:\n", cm) 
# 7. Prediction for a new flower 
sample = [[5.0, 3.6, 1.4, 0.2]] 
print("\nPrediction for sample:", 
iris.target_names[model.predict(sample)][0])