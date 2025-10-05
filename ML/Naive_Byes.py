# Import necessary libraries 
import pandas as pd 
from sklearn.model_selection import train_test_split 
from sklearn.naive_bayes import GaussianNB 
from sklearn.metrics import accuracy_score, classification_report 
 
# Load dataset 
columns = ["Pregnancies", "Glucose", "BloodPressure", 
"SkinThickness",  
           "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", 
"Outcome"] 
data = pd.read_csv("D:\Teaching Material\Machine 
Learning\Assignment7(b)\diabetes_dataset.csv",header=None,name
 s=columns) 
# Show first 5 rows 
print("First 5 rows of dataset:") 
print(data.head()) 
X = data.drop("Outcome", axis=1)   # Drop Outcome column → 
features 
y = data["Outcome"]   
# Split into train and test sets (80% train, 20% test) 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, 
random_state=42) 
# Initialize Gaussian Naive Bayes model 
model = GaussianNB() 
# Train the model 
model.fit(X_train, y_train) 
# Make predictions 
y_pred = model.predict(X_test) 
# Evaluate the model 
print("Accuracy:", accuracy_score(y_test, y_pred)) 
print("\nClassification Report:\n", classification_report(y_test, 
y_pred)) 
# Sample prediction: 
# Format: [Pregnancies, Glucose, BloodPressure, SkinThickness, 
Insulin, BMI, DiabetesPedigreeFunction, Age] 
sample = [[6,148,72,35,0,33.6,0.627,50]] 
prediction = model.predict(sample) 
 
if prediction[0] == 1: 
    print("\nThe sample input is predicted to HAVE diabetes.") 
else: 
    print("\nThe sample input is predicted to NOT have diabetes.") 