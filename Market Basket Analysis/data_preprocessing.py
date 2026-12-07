import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_excel("Online Retail.xlsx")

print(df.head())
print(df.info())
print("Original Data Shape:", df.shape)

# Data Cleaning
df = df.drop_duplicates()

df = df.dropna(subset=["Description"])

df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]

df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]

# Save cleaned data
print("Data after cleaning:")
print(df.shape)

df.to_csv("cleaned_retail.csv", index=False)

# Prepare Transactions

transactions = df.groupby("InvoiceNo")["Description"].apply(list)

print("Number of Transactions:", len(transactions))
print("Example Transaction:")
print(transactions.iloc[0])

transactions.to_csv("transactions.csv")

# One-Hot Encoding

basket = df.groupby(["InvoiceNo", "Description"])["Quantity"].sum().unstack().fillna(0)

basket = basket.map(lambda x: 1 if x > 0 else 0)

basket.to_csv("basket_encoded.csv")

print("Basket Shape:", basket.shape)
print("Basket file saved successfully!")

print("Missing Values:", basket.isnull().sum().sum())
print("Unique Values:", basket.stack().unique())
print("Final Shape:", basket.shape)