import pandas as pd 
from sklearn.datasets import load_iris 
from sklearn.preprocessing import LabelEncoder 
# Step 1: Load the Iris dataset 
iris = load_iris() 
df = pd.DataFrame(data=iris.data, columns=iris.feature_names) 
# Step 2: Add the species column using human-readable names 
df['species'] = [iris.target_names[i] for i in iris.target] 
# Step 3: Label Encode the 'species' column 
le = LabelEncoder() 
df['species_encoded'] = le.fit_transform(df['species']) 
# Step 4: Display the original and encoded data 
print("Original DataFrame with Categorical 'species':") 
print(df[['species']].head()) 
print("\nDataFrame after Label Encoding:") 
print(df[['species', 'species_encoded']].head()) 
# Step 5: Show label mapping 
print("\nLabel Encoding Mapping:") 
for class_label, encoded_val in zip(le.classes_, 
le.transform(le.classes_)): 
print(f"{class_label} → {encoded_val}") 