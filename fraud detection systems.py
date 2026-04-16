
"""Starting by importing libraries for data processing, model training, and visualization, followed by loading and preparing the dataset
for analysis. Scaling the data, splitting it into training and testing sets, and configuring the AutoEncoder model to detect fraudulent
transactions based on anomaly scores, while evaluating results using performance metrics and visualizations.
"""

# Importing required libraries
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')
import matplotlib.pyplot as plt
import seaborn as sns
from pyod.models.auto_encoder import AutoEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import os


# Loading the dataset into a pandas DataFrame
credit_card_data = pd.read_csv("D:/datasets/creditcard.csv")

# Showing the first few records to understand the data structure
print(credit_card_data.head())

# Separating the features and target variable
X = credit_card_data.drop(columns=['Class'])
y = credit_card_data['Class']

# Checking the distribution of target classes to see if the data is imbalanced
print("Class distribution:\n", y.value_counts())

# Normalizing the feature data to ensure all features are on the same scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Splitting the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Defining the AutoEncoder model configuration with hidden layers and contamination rate
contamination = 0.01
hidden_neuron_list = [64, 32, 32, 64]

# Initializing the AutoEncoder model with the specified configuration
clf = AutoEncoder(contamination=contamination, hidden_neuron_list=hidden_neuron_list, verbose=1)

# Training the AutoEncoder model using the training data
clf.fit(X_train)

# Predicting the class labels for the test data
y_pred = clf.predict(X_test)

# Evaluating the model by printing the confusion matrix
conf_matrix = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:\n", conf_matrix)

# Evaluating the model's performance using a classification report
class_report = classification_report(y_test, y_pred)
print("Classification Report:\n", class_report)

# Visualizing the confusion matrix to see the model's prediction results
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', cbar=False)
plt.title('Confusion Matrix for Fraud Detection')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.show()

# Extracting the fraudulent transactions from the test set
fraudulent_transactions = X_test[y_pred == 1]

# Converting the fraudulent transactions to a DataFrame for better readability
fraudulent_transactions_df = pd.DataFrame(fraudulent_transactions, columns=X.columns)

# Displaying a sample of the fraudulent transactions detected by the model
print("Fraudulent Transactions Sample:\n", fraudulent_transactions_df.head())

# Plotting the anomaly scores for the test instances to visualize potential outliers
y_scores = clf.decision_scores_

plt.figure(figsize=(10, 6))
plt.plot(y_scores, color='red')
plt.axhline(y=clf.threshold_, color='blue', linestyle='dotted', label='Threshold')
plt.title('Anomaly Scores with Threshold')
plt.xlabel('Test Instances')
plt.ylabel('Anomaly Scores')
plt.legend()
plt.show()

# Plotting the distribution of anomaly scores to get insights on how the scores are distributed
plt.figure(figsize=(10, 6))
sns.histplot(y_scores, kde=True, color='purple')
plt.title('Distribution of Anomaly Scores')
plt.xlabel('Anomaly Score')
plt.ylabel('Frequency')
plt.show()