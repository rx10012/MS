from sklearn import datasets 
from sklearn.model_selection import train_test_split 
from sklearn.svm import SVC 
from sklearn.metrics import accuracy_score, confusion_matrix 
# 1. Load dataset 
wine = datasets.load_wine() 
X = wine.data 
y = wine.target 
# 2. Split dataset 
X_train, X_test, y_train, y_test = train_test_split( 
X, y, test_size=0.3, random_state=42 
) 
# 3. Train Linear SVM 
model = SVC(kernel='linear', C=1.0, random_state=42) 
model.fit(X_train, y_train) 
# 4. Predictions 
y_pred = model.predict(X_test) 
# 5. Evaluation 
print("Accuracy:", accuracy_score(y_test, y_pred)) 
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred)) 
# 6. Example prediction 
sample = [X_test[0]] 
print("\nPrediction for sample:", 
wine.target_names[model.predict(sample)][0])