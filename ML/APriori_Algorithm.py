import pandas as pd 
from mlxtend.frequent_patterns import apriori, association_rules 
from mlxtend.preprocessing import TransactionEncoder 
# Sample Market Basket Dataset (replace with your actual data) 
dataset = [['Milk', 'Onion', 'Nutmeg', 'Kidney Beans', 'Eggs', 'Yogurt'], 
['Dill', 'Onion', 'Nutmeg', 'Kidney Beans', 'Eggs', 'Yogurt'], 
['Milk', 'Apple', 'Kidney Beans', 'Eggs'], 
['Milk', 'Unicorn', 'Corn', 'Kidney Beans', 'Yogurt'], 
['Corn', 'Onion', 'Onion', 'Kidney Beans', 'Ice cream', 'Eggs']] 
# Convert the dataset into a one-hot encoded DataFrame 
te = TransactionEncoder() 
te_ary = te.fit(dataset).transform(dataset) 
df = pd.DataFrame(te_ary, columns=te.columns_) 
# Generate frequent itemsets using Apriori 
frequent_itemsets = apriori(df, min_support=0.6, 
use_colnames=True) 
# Generate association rules 
rules = association_rules(frequent_itemsets, metric="confidence", 
min_threshold=0.7,num_itemsets=5) 
# Display frequent itemsets 
print("Frequent Itemsets:") 
print(frequent_itemsets) 
# Display association rules 
print("\nAssociation Rules:") 
print(rules[['antecedents', 'consequents', 'support', 'confidence', 
'lift']]) 