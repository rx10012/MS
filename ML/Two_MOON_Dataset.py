import numpy as np 
import matplotlib.pyplot as plt 
from sklearn.datasets import make_moons 
from sklearn.model_selection import train_test_split 
from sklearn.neural_network import MLPClassifier 
 
# 1. Generate two moons dataset 
X, y = make_moons(n_samples=1000, noise=0.2, random_state=42) 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, 
random_state=42) 
 
# 2. Define and train Neural Network with 10 hidden units 
model = MLPClassifier(hidden_layer_sizes=(10,), activation='relu', 
solver='adam', max_iter=2000, random_state=42) 
model.fit(X_train, y_train) 
 
# 3. Plot decision boundary 
def plot_decision_boundary(model, X, y): 
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5 
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5 
    h = 0.01 
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), 
                         np.arange(y_min, y_max, h)) 
     
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]) 
    Z = Z.reshape(xx.shape) 
 
    plt.contourf(xx, yy, Z, alpha=0.4) 
    plt.scatter(X[:, 0], X[:, 1], c=y, s=20, edgecolor='k') 
plt.show() 
plot_decision_boundary(model, X, y) 