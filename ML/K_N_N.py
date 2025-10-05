import matplotlib.pyplot as plt 
import mglearn 
from sklearn.neighbors import KNeighborsClassifier 
from sklearn.model_selection import train_test_split 
from sklearn.metrics import accuracy_score, confusion_matrix 
 
# 1. Load the Forge dataset 
X, y = mglearn.datasets.make_forge() 
# 2. Split dataset into training and testing 
X_train, X_test, y_train, y_test = train_test_split(X, y, 
random_state=42) 
# 3. Create KNN model (k=3) 
knn = KNeighborsClassifier(n_neighbors=3) 
knn.fit(X_train, y_train) 
# 4. Predictions 
y_pred = knn.predict(X_test) 
# 5. Accuracy 
print("Accuracy:", accuracy_score(y_test, y_pred)) 
# 6. Confusion Matrix 
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred)) 
# 7. Visualization of decision boundary 
mglearn.plots.plot_2d_separator(knn, X, fill=True, eps=0.5, 
alpha=0.5) 
mglearn.discrete_scatter(X[:, 0], X[:, 1], y) 
plt.legend(["Class 0", "Class 1"], loc=4) 
plt.xlabel("Feature 1") 
plt.ylabel("Feature 2") 
plt.title("KNN Decision Boundary (k=3)") 
plt.show()