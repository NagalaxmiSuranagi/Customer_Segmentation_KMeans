
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# Load dataset
data = pd.read_csv("Mall_Customers.csv")

# Select features
X = data[['Annual Income (k$)', 'Spending Score (1-100)']]

# Scale data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply K-Means
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
data['Cluster'] = kmeans.fit_predict(X_scaled)

# Calculate cluster averages
cluster_analysis = data.groupby('Cluster')[
    ['Annual Income (k$)', 'Spending Score (1-100)']
].mean()

print("CUSTOMER CLUSTER ANALYSIS")
print(cluster_analysis)

# Assign category names based on average values
def customer_category(row):
    income = row['Annual Income (k$)']
    spending = row['Spending Score (1-100)']

    if income >= 60 and spending >= 60:
        return "Premium Customers"
    elif income < 60 and spending >= 60:
        return "High Spending Customers"
    elif income >= 60 and spending < 40:
        return "Careful High-Income Customers"
    elif income < 60 and spending < 40:
        return "Budget Customers"
    else:
        return "Average Customers"

# Add customer categories
data['Customer_Category'] = data.apply(customer_category, axis=1)

# Display results
print("\nCUSTOMER SEGMENTATION RESULTS")
print(data[['CustomerID', 'Annual Income (k$)',
            'Spending Score (1-100)', 'Cluster',
            'Customer_Category']].head(20))

# Save results
data.to_csv("Customer_Segmentation_Results.csv", index=False)

print("\nResults saved successfully!")

# Plot graph
plt.figure(figsize=(10, 6))

plt.scatter(
    X['Annual Income (k$)'],
    X['Spending Score (1-100)'],
    c=data['Cluster'],
    cmap='rainbow',
    s=50
)

plt.title("Customer Segmentation using K-Means")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.colorbar(label="Cluster")
plt.grid(True)
plt.show()


# Final Customer Analysis

print("\n========== CUSTOMER ANALYSIS ==========")

# Total customers
print("Total Customers:", len(data))

# Total clusters
print("Total Clusters:", data['Cluster'].nunique())

# Customer category count
print("\nCustomer Category Count:")
print(data['Customer_Category'].value_counts())

# Average income and spending
print("\nAverage Income and Spending:")
print(data.groupby('Customer_Category')[
    ['Annual Income (k$)', 'Spending Score (1-100)']
].mean())

# Category visualization
data['Customer_Category'].value_counts().plot(
    kind='bar',
    figsize=(10, 5),
    title='Number of Customers in Each Category'
)

plt.xlabel("Customer Category")
plt.ylabel("Number of Customers")
plt.xticks(rotation=25, ha='right')
plt.tight_layout()
plt.show()

print("\nPROJECT EXECUTED SUCCESSFULLY!")
