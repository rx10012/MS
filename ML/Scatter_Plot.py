import pandas as pd 
import seaborn as sns 
import matplotlib.pyplot as plt 
from sklearn.datasets import load_iris 
# Step 1: Load the Iris dataset  
column_names = ['sepal_length', 'sepal_width', 'petal_length', 
'petal_width'] 
iris=load_iris() 
df=pd.DataFrame(data=iris.data,columns=column_names) 
df['species']=iris.target 
# Step 2: Display the first 5 rows 
print("First 5 rows of the Iris dataset:") 
print(df.head()) 
# Step 3: Create a scatter plot: Sepal Length vs Sepal Width 
plt.figure(figsize=(8, 6)) 
sns.scatterplot(data=df, x='sepal_length', y='sepal_width', 
hue='species', palette='Set2') 
plt.title('Scatter Plot: Sepal Length vs Sepal Width (Iris Dataset)') 
plt.xlabel('Sepal Length (cm)') 
plt.ylabel('Sepal Width (cm)') 
plt.legend(title='Species') 
plt.grid(True) 
plt.show()