import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# ==========================================
# 1. SETUP AND IMPORTS
# ==========================================
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['axes.titlesize'] = 15

# ==========================================
# 2. LOAD AND INSPECT DATA
# ==========================================
# Replace 'dataset.csv' with your actual file name
try:
    df = pd.read_csv('dataset.csv')
    print("--- Data Inspection ---")
    print(f"Shape: {df.shape}")
    print("\nColumn Types:")
    print(df.dtypes)
    print("\nMissing Values:")
    print(df.isnull().sum())
    print("\nSample Rows:")
    print(df.head())
except FileNotFoundError:
    print("Error: dataset.csv not found. Please ensure the file is in the directory.")

# ==========================================
# 3. EDA (DISTRIBUTIONS AND CORRELATIONS)
# ==========================================
print("\n--- Statistical Summary ---")
print(df.describe())

# Correlation Heatmap
# Note: This only works on numerical columns
numeric_df = df.select_dtypes(include=[np.number])
correlation_matrix = numeric_df.corr()

print("\n--- Correlation Matrix ---")
print(correlation_matrix)

# ==========================================
# 4. VISUALIZATION (THE TRIO)
# ==========================================

# Plot 1: Distribution (Histogram)
# Replace 'Target' with your actual target column name
plt.figure()
sns.histplot(df[df.columns[-1]], kde=True, color='blue')
plt.title(f'Distribution of {df.columns[-1]}')
plt.xlabel('Value')
plt.ylabel('Frequency')
plt.show()

# Plot 2: Relationship (Scatter Plot)
# Replace columns if necessary
plt.figure()
sns.scatterplot(x=df.columns[0], y=df.columns[-1], data=df)
plt.title(f'Relationship: {df.columns[0]} vs {df.columns[-1]}')
plt.show()

# Plot 3: Outliers (Box Plot)
plt.figure()
sns.boxplot(x=df[df.columns[-1]], color='orange')
plt.title(f'Outliers in {df.columns[-1]}')
plt.show()

# ==========================================
# 5. KEY OBSERVATIONS (PLACEHOLDERS)
# ==========================================
"""
OBSERVATION 1: The distribution of the target variable shows [Symmetry/Skewness].
OBSERVATION 2: Column [X] has a strong correlation of [Value] with the target.
OBSERVATION 3: The box plot revealed [Number] outliers that may need cleaning.
"""

# ==========================================
# 6. SUMMARY QUESTIONS
# ==========================================
"""
Top 3 Insights:
1. [Insert Insight 1]
2. [Insert Insight 2]
3. [Insert Insight 3]

Strongest Plot:
The [Name of Plot] gave the strongest insight because it clearly showed [Pattern].

Data Issues:
I identified [Outliers/Missing Data/Skewness] which needs to be addressed before training.
"""