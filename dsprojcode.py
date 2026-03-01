#importing other libraries
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors
# Loading the Dataset
# Loading the Dataset
df = pd.read_excel("dataset for project.xlsx")
print(df)
# Cleaning the data
df.dropna(subset=['CustomerID'], inplace=True)  # Remove missing Customer IDs
df = df[df['Quantity'] > 0]  # Remove negative quantities
df.drop_duplicates(inplace=True)  # Remove duplicates
print(df)
# Find the 10 most popular products 
popular_items = df['Description'].value_counts().head(10)
print("Most Popular Products:\n", popular_items)
# Creating Customer-Product Matrix
customer_product_matrix = df.pivot_table(index='CustomerID', columns='StockCode', values='Quantity', fill_value=0)
sparse_matrix = csr_matrix(customer_product_matrix)
print(sparse_matrix)
# Item-based Recommendation (Find Similar Products)
model = NearestNeighbors(metric='cosine', algorithm='brute')
model.fit(sparse_matrix.T)  # Train on product data
# Example: Recommend Similar Products for a Given Product ID
product_id = customer_product_matrix.columns[10]  # Choosing first product as an example
item_index = list(customer_product_matrix.columns).index(product_id)
# Reshape the input data to a 2D array
distances, indices = model.kneighbors(sparse_matrix.T[item_index].toarray().reshape(1, -1), n_neighbors=5) 
# toarray() converts the sparse matrix to a dense numpy array
# reshape(1, -1) reshapes it to a 2D array with one row and the necessary number of columns
#final output
recommended_products = [customer_product_matrix.columns[i] for i in indices.flatten()]
print("Recommended Products for Product ID", product_id, ":", recommended_products)

