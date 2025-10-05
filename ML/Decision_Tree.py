import pandas as pd 
from sklearn.tree import DecisionTreeClassifier, plot_tree 
import matplotlib.pyplot as plt 
from sklearn.preprocessing import LabelEncoder 
# Step 2: Load dataset from local CSV file 
df = pd.read_csv("D:\Teaching Material\Machine 
Learning\Assignment 8\Play_tennis.csv") 
# Step 3: Encode categorical variables 
le = LabelEncoder() 
for col in df.columns: 
df[col] = le.fit_transform(df[col]) 
# Step 4: Split features (X) and target (y) 
X = df[['Outlook','Temperature','Humidity','Wind']] 
y = df['Play Tennis'] 
# Step 5: Train Decision Tree 
model = DecisionTreeClassifier(criterion='entropy') 
model.fit(X, y) 
# Step 6: Visualize Decision Tree 
plt.figure(figsize=(10,6)) 
plot_tree(model,  
feature_names=['Outlook','Temperature','Humidity','Wind'],  
class_names=['No','Yes'],  
f
 illed=True) 
plt.show()