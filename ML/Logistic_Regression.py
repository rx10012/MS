from sklearn.datasets import load_iris 
from sklearn.linear_model import LogisticRegression 
from sklearn.model_selection import train_test_split 
from sklearn.metrics import accuracy_score, classification_report 
# 1. Load the dataset 
iris = load_iris() 
X = iris.data  # Features 
y = iris.target  # Target labels 
# 2. Split into training and testing sets (80% train, 20% test) 
X_train, X_test, y_train, y_test = train_test_split( 
X, y, test_size=0.2, random_state=42 
) 
# 3. Create and train Logistic Regression model 
model = LogisticRegression(max_iter=200) 
model.fit(X_train, y_train) 
# 4. Make predictions 
y_pred = model.predict(X_test) 
# 5. Evaluate accuracy 
print("Accuracy:", accuracy_score(y_test, y_pred)) 
# Print classification report 
print("\nClassification Report:\n") 
print(classification_report(y_test, y_pred, 
target_names=iris.target_names)) 
# 6. Test prediction on a sample 
sample = [[5.1, 3.5, 1.4, 0.2]]  # Example flower features 
pred_class = iris.target_names[model.predict(sample)[0]] 
print("\nSample Prediction:", pred_class)