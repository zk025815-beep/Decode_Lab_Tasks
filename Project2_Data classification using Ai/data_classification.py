# ==============================================================================
# PROJECT: Data Classification Using AI (Iris Flower Species Classification)
# ROLE: Senior Machine Learning Engineer & Python Mentor
# DIFFICULTY: Beginner-Friendly, Production-Quality, Thoroughly Documented
# ==============================================================================
# This project is a complete, self-contained Python script designed to teach the
# fundamentals of supervised machine learning and classification. It guides you
# through importing libraries, loading data, conducting Exploratory Data Analysis
# (EDA), data cleaning/prep, model training, validation, and real-time inference.
# ==============================================================================

# ==============================================================================
# SECTION 1: Import Libraries
# ==============================================================================
# We start by importing the standard libraries required for data manipulation,
# visualization, machine learning model building, and evaluation.
import numpy as np             # For efficient numerical operations and arrays
import pandas as pd            # For data manipulation and tabular analysis (DataFrames)
import matplotlib.pyplot as plt # For basic plotting and figure layout control
import seaborn as sns          # For high-level, beautiful statistical visualizations

# Import Scikit-learn components
from sklearn import datasets                     # Contains classic toy datasets including Iris
from sklearn.model_selection import train_test_split # To split our dataset into train and test sets
from sklearn.tree import DecisionTreeClassifier   # Our primary Decision Tree classifier model
from sklearn.neighbors import KNeighborsClassifier # Our secondary KNN classifier model (Bonus)
from sklearn import tree                         # For text or graphical decision tree representation
from sklearn.metrics import (
    accuracy_score,                              # Metric to measure model's accuracy
    confusion_matrix,                             # Table to evaluate classification performance
    classification_report,                       # Summary of precision, recall, and F1-score
    ConfusionMatrixDisplay                       # Utility to plot confusion matrix nicely
)

print("=" * 70)
print(" SECTION 1: LIBRARIES IMPORTED SUCCESSFULLY ")
print("=" * 70)


# ==============================================================================
# SECTION 2: Load Dataset
# ==============================================================================
print("\n" + "=" * 70)
print(" SECTION 2: LOADING AND INSPECTING DATASET ")
print("=" * 70)

# Load the built-in Iris dataset from scikit-learn
iris = datasets.load_iris()

# The Iris dataset contains:
# - iris.data: The numeric feature matrix (150 samples, 4 features each)
# - iris.target: The target numeric labels (0, 1, 2) corresponding to species
# - iris.feature_names: Column labels ('sepal length (cm)', etc.)
# - iris.target_names: String names of target classes ('setosa', 'versicolor', 'virginica')

# 1. Convert the dataset into a Pandas DataFrame for easy analysis and visualization
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)

# 2. Add the target column (representing species) to the DataFrame
df['species_id'] = iris.target

# Map target IDs (0, 1, 2) to their actual target names ('setosa', 'versicolor', 'virginica')
df['species'] = df['species_id'].map({i: name for i, name in enumerate(iris.target_names)})

# 3. Display the first five rows of the DataFrame
print("\n---> First 5 Rows of the Dataset:")
print(df.head())

# 4. Display dataset shape (Rows, Columns)
print(f"\n---> Dataset Shape: {df.shape[0]} rows, {df.shape[1]} columns")

# 5. Display dataset information (data types, memory usage, non-null counts)
print("\n---> Dataset Information:")
df.info()

# 6. Display summary statistics for numerical features
print("\n---> Summary Statistics:")
print(df.describe())

# 7. Check for missing (null) values in each column
print("\n---> Missing Values Check:")
print(df.isnull().sum())

# 8. Display target class distribution (ensuring a balanced dataset)
print("\n---> Class Distribution (Species Count):")
print(df['species'].value_counts())


# ==============================================================================
# SECTION 3: Exploratory Data Analysis (EDA)
# ==============================================================================
print("\n" + "=" * 70)
print(" SECTION 3: EXPLORATORY DATA ANALYSIS (EDA) ")
print("=" * 70)

print("\n---> EDA Summary & Observations:")
print("1. Relationship Pairplot: A pairwise scatter plot helps visualize how features")
print("   cluster and separate. Petal length and petal width show highly distinct clusters,")
print("   making them excellent indicators for separating 'setosa' from the other species.")
print("2. Correlation Heatmap: Strong positive correlation is observed between Petal Length")
print("   and Petal Width (approx. 0.96). Sepal Length also correlates strongly with both")
print("   petal measurements. Sepal Width shows weak or slightly negative correlations with")
print("   other variables.")

# Note: The actual plots will be generated, displayed, and saved in Section 8.


# ==============================================================================
# SECTION 4: Data Preparation
# ==============================================================================
print("\n" + "=" * 70)
print(" SECTION 4: DATA PREPARATION ")
print("=" * 70)

# 1. Separate features (X) and target (y)
# X contains the input variables (features) - sepal and petal dimensions
X = df[iris.feature_names] 
# y contains the target label we want to predict (flower species IDs 0, 1, 2)
y = df['species_id']

# 2. Split the dataset into training (80%) and testing sets (20%)
# - test_size=0.2 defines the 20% test split.
# - random_state=42 is set for reproducibility (ensures identical splits across runs).
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Total features size: {X.shape}")
print(f"Training features size: {X_train.shape}")
print(f"Testing features size: {X_test.shape}")
print("Data split verified successfully.")


# ==============================================================================
# SECTION 5: Build Classification Model (Decision Tree)
# ==============================================================================
print("\n" + "=" * 70)
print(" SECTION 5: BUILDING THE PRIMARY DECISION TREE MODEL ")
print("=" * 70)

# 1. Instantiate the Decision Tree Classifier
# We set random_state=42 to guarantee consistent tree generation.
dt_model = DecisionTreeClassifier(random_state=42)

# 2. Train (fit) the model on the training data
dt_model.fit(X_train, y_train)
print("DecisionTree Classifier trained successfully.")

# 3. Predict the flower species for the test data
y_pred_dt = dt_model.predict(X_test)
print("Test dataset predictions complete.")


# ==============================================================================
# SECTION 6: Model Evaluation (Decision Tree)
# ==============================================================================
print("\n" + "=" * 70)
print(" SECTION 6: MODEL EVALUATION & METRICS EXPLANATIONS ")
print("=" * 70)

# 1. Calculate accuracy score
dt_accuracy = accuracy_score(y_test, y_pred_dt)
print(f"\n---> Model Accuracy Score: {dt_accuracy:.4f} ({dt_accuracy * 100:.2f}%)")

# 2. Compute Confusion Matrix
dt_conf_matrix = confusion_matrix(y_test, y_pred_dt)
print("\n---> Confusion Matrix:")
print(dt_conf_matrix)

# 3. Generate Classification Report
dt_class_report = classification_report(y_test, y_pred_dt, target_names=iris.target_names)
print("\n---> Classification Report:")
print(dt_class_report)

print("-" * 70)
print("METRIC EXPLANATIONS FOR BEGINNERS:")
print("1. Accuracy: The ratio of correctly predicted instances to total instances.")
print("   Formula: (True Positives + True Negatives) / Total Samples")
print("2. Confusion Matrix: A grid showing raw correct vs. incorrect predictions.")
print("   - Rows represent ACTUAL classes; Columns represent PREDICTED classes.")
print("   - Diagonal elements represent correct predictions.")
print("3. Precision: Out of all instances predicted as a certain class, how many were correct?")
print("   Formula: True Positives / (True Positives + False Positives)")
print("4. Recall (Sensitivity): Out of all actual instances of a class, how many did the model find?")
print("   Formula: True Positives / (True Positives + False Negatives)")
print("5. F1-Score: The harmonic mean of Precision and Recall. It provides a balanced metric,")
print("   especially useful if classes are imbalanced.")
print("   Formula: 2 * (Precision * Recall) / (Precision + Recall)")
print("=" * 70)


# ==============================================================================
# SECTION 12 (Bonus): KNN Model & Comparison
# ==============================================================================
print("\n" + "=" * 70)
print(" SECTION 12 (BONUS): KNN MODEL & PERFORMANCE COMPARISON ")
print("=" * 70)

# 1. Instantiate the K-Nearest Neighbors Classifier (using standard K=3 neighbors)
knn_model = KNeighborsClassifier(n_neighbors=3)

# 2. Train the KNN model on training data
knn_model.fit(X_train, y_train)
print("KNN Classifier trained successfully.")

# 3. Predict the test data with KNN
y_pred_knn = knn_model.predict(X_test)

# 4. Calculate KNN accuracy
knn_accuracy = accuracy_score(y_test, y_pred_knn)

# 5. Display comparison
print("\n---> Model Comparison:")
print(f" - Decision Tree Accuracy: {dt_accuracy * 100:.2f}%")
print(f" - K-Nearest Neighbors (KNN) Accuracy: {knn_accuracy * 100:.2f}%")

if dt_accuracy > knn_accuracy:
    best_model = "Decision Tree"
    print(f"\nResult: Decision Tree performed better than KNN on the test set.")
elif knn_accuracy > dt_accuracy:
    best_model = "KNN"
    print(f"\nResult: K-Nearest Neighbors (KNN) performed better than Decision Tree on the test set.")
else:
    best_model = "Both (Tied)"
    print(f"\nResult: Both models performed equally well with {dt_accuracy * 100:.2f}% accuracy!")


# ==============================================================================
# SECTION 7: Predict New Samples (Interactive Console)
# ==============================================================================
print("\n" + "=" * 70)
print(" SECTION 7: PREDICT NEW SAMPLES (INTERACTIVE USER INPUT) ")
print("=" * 70)
print("Let's test our models on custom data! Please enter the features below.")
print("Typical values: Sepal: 4.0-8.0cm (L), 2.0-4.5cm (W) | Petal: 1.0-7.0cm (L), 0.1-2.5cm (W)")
print("-" * 70)

# Helper function to get valid numeric input from the user
def get_numeric_input(prompt, min_val=0.1, max_val=15.0):
    while True:
        try:
            val = float(input(prompt))
            if min_val <= val <= max_val:
                return val
            else:
                print(f"   [!] Please enter a realistic value between {min_val} and {max_val} cm.")
        except ValueError:
            print("   [!] Invalid input. Please enter a valid decimal number.")

# Collect sample dimensions
sepal_length = get_numeric_input("Enter Sepal Length (in cm): ", 3.0, 10.0)
sepal_width  = get_numeric_input("Enter Sepal Width (in cm):  ", 1.5, 6.0)
petal_length = get_numeric_input("Enter Petal Length (in cm): ", 0.5, 8.0)
petal_width  = get_numeric_input("Enter Petal Width (in cm):  ", 0.05, 3.0)

# Create a sample DataFrame matching training features format
user_sample = pd.DataFrame(
    [[sepal_length, sepal_width, petal_length, petal_width]], 
    columns=iris.feature_names
)

# Predict species using the Decision Tree Classifier (primary model)
dt_pred_id = dt_model.predict(user_sample)[0]
dt_pred_species = iris.target_names[dt_pred_id]

# Predict species using the KNN Classifier (for comparison/demonstration)
knn_pred_id = knn_model.predict(user_sample)[0]
knn_pred_species = iris.target_names[knn_pred_id]

print("-" * 70)
print("FINAL PREDICTIONS:")
print(f" -> [Primary Model] Decision Tree predicts species: {dt_pred_species.upper()}")
print(f" -> [Bonus Model]   K-Nearest Neighbors predicts species: {knn_pred_species.upper()}")
print("=" * 70)


# ==============================================================================
# SECTION 8: Visualizations
# ==============================================================================
print("\n" + "=" * 70)
print(" SECTION 8: GENERATING VISUALIZATIONS ")
print("=" * 70)
print("Generating and saving plots. Close each popup plot window to continue...")

# Use interactive plotting style
sns.set_theme(style="whitegrid")

# Plot 1: Dataset Pairplot
# Pairwise plotting of features colored by species to visualize separable boundaries.
pair_plot = sns.pairplot(df.drop(columns=['species_id']), hue='species', palette='viridis')
plt.suptitle("Iris Dataset Pairplot (Feature Interactions)", y=1.02, fontsize=14, fontweight='bold')
plt.savefig("dataset_pairplot.png", bbox_inches='tight')
print(" - Saved 'dataset_pairplot.png'")
plt.show()

# Plot 2: Confusion Matrix Heatmap
# Visualizes true positives, false positives, etc. for our primary model.
plt.figure(figsize=(6, 5))
ConfusionMatrixDisplay.from_predictions(
    y_test, 
    y_pred_dt, 
    display_labels=iris.target_names, 
    cmap='Blues', 
    ax=plt.gca()
)
plt.title("Confusion Matrix Heatmap (Decision Tree)", fontsize=12, fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig("confusion_matrix.png", bbox_inches='tight')
print(" - Saved 'confusion_matrix.png'")
plt.show()

# Plot 3: Feature Importance Bar Chart
# Explains which features our Decision Tree model used most heavily to classify.
plt.figure(figsize=(8, 4))
importances = dt_model.feature_importances_
indices = np.argsort(importances)
plt.barh(range(X.shape[1]), importances[indices], align='center', color='#3498db')
plt.yticks(range(X.shape[1]), [iris.feature_names[i] for i in indices])
plt.xlabel('Importance Score')
plt.title('Feature Importances (Decision Tree Classifier)', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig("feature_importance.png", bbox_inches='tight')
print(" - Saved 'feature_importance.png'")
plt.show()

# Plot 4: Correlation Heatmap
# Visualizes linear correlations between dataset features.
plt.figure(figsize=(8, 6))
# Select only numeric features
numeric_cols = df[iris.feature_names].copy()
correlation_matrix = numeric_cols.corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
plt.title("Correlation Heatmap (Iris Features)", fontsize=12, fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig("correlation_heatmap.png", bbox_inches='tight')
print(" - Saved 'correlation_heatmap.png'")
plt.show()

print("\nAll visualizations saved successfully in the directory!")
print("Script execution complete. Feel free to re-run or study the explanations below.")
print("=" * 70)


# ==============================================================================
# SECTION 10: Documentation
# ==============================================================================
"""
================================================================================
SECTION 10: IN-DEPTH DOCUMENTATION FOR LEARNERS
================================================================================

1. WHAT IS SUPERVISED LEARNING?
   Supervised learning is a type of Machine Learning where a model is trained 
   on a labeled dataset. A labeled dataset consists of inputs (features) and 
   their corresponding correct outputs (targets or labels). The model learns a 
   mapping function from the input features to the target, allowing it to predict
   labels for new, unseen data.
   Analogy: A student learning math using a textbook with questions and an answer key.

2. WHAT IS CLASSIFICATION?
   Classification is a sub-category of supervised learning where the target variable 
   is categorical (discrete labels). The goal is to predict which category (class)
   an input belongs to.
   Examples: Email classification (Spam vs. Not Spam), Image recognition 
   (Cat vs. Dog), or Flower Species classification (Setosa vs. Versicolor vs. Virginica).

3. WHY WAS DECISION TREE CHOSEN?
   - Highly Interpretive: Decision Trees mimic human decision-making. You can print
     or draw the tree and trace exactly why a specific choice was made.
   - Requires Minimal Preparation: It handles both linear and non-linear relationships
     without needing data scaling/normalization.
   - Feature Importance: It automatically calculates which features are most useful
     for splitting and classifying data.

4. WHAT IS TRAIN-TEST SPLIT?
   To evaluate a model's real-world capability, we cannot test it on the same data
   it was trained on (this would lead to 'overfitting', where the model memorizes 
   training answers but fails on new problems). We split our dataset:
   - Training Set (typically 80%): Used to train the model.
   - Testing Set (typically 20%): Kept hidden from the model, used solely to test 
     and score its performance on unseen data.

5. WHAT IS MODEL ACCURACY?
   Accuracy represents the percentage of correct predictions out of all predictions made.
   While a good general indicator, it can be misleading on imbalanced datasets (e.g.,
   if 99% of emails are not spam, a model that classifies everything as "not spam" 
   has 99% accuracy but is completely useless).

6. EXPLAIN CONFUSION MATRIX:
   A Confusion Matrix is a tabular layout that shows the performance of a classification 
   model by comparing actual target values with model predictions.
   For a 3-class problem (Iris Setosa, Versicolor, Virginica), it is a 3x3 grid:
   - Columns = Predicted labels
   - Rows = Actual labels
   - Diagonal values represent correct predictions (True Positives).
   - Off-diagonal values show errors (e.g. predicting Versicolor when it was actually Virginica).

7. EXPLAIN PRECISION, RECALL, AND F1-SCORE:
   - Precision: Precision answers the question: "Of all the inputs predicted as class X, 
     how many actually belonged to class X?" (Quality of positive predictions)
   - Recall (Sensitivity): Recall answers: "Of all the actual class X inputs in the 
     dataset, how many did the model successfully identify?" (Completeness of model)
   - F1-Score: The harmonic mean of precision and recall. It balances the trade-off 
     between high precision (fewer errors) and high recall (fewer missed cases).

8. EXPLAIN HOW THE PREDICTION WORKS:
   When new numbers are entered:
   1. The numerical dimensions (e.g. Sepal Length, Petal Width) are fed into the 
      trained Decision Tree model.
   2. The model traverses down the tree structure by asking boolean questions
      (e.g., "Is Petal Length <= 2.45 cm?").
   3. Based on the responses, the sample lands in a 'leaf node' representing one
      of the three species.
   4. The numeric label (0, 1, or 2) is mapped back to the name ('setosa', 
      'versicolor', 'virginica') and displayed to the user.
"""


# ==============================================================================
# SECTION 11: Sample Output Reference
# ==============================================================================
"""
================================================================================
SECTION 11: SAMPLE OUTPUT REFERENCE
================================================================================
Below is a transcript showing an example of how the console prints look when 
running the script:

======================================================================
 SECTION 1: LIBRARIES IMPORTED SUCCESSFULLY 
======================================================================

======================================================================
 SECTION 2: LOADING AND INSPECTING DATASET 
======================================================================

---> First 5 Rows of the Dataset:
   sepal length (cm)  sepal width (cm)  petal length (cm)  petal width (cm)  species_id  species
0                5.1               3.5                1.4               0.2           0   setosa
1                4.9               3.0                1.4               0.2           0   setosa
2                4.7               3.2                1.3               0.2           0   setosa
3                4.6               3.1                1.5               0.2           0   setosa
4                5.0               3.6                1.4               0.2           0   setosa

---> Dataset Shape: 150 rows, 6 columns

---> Dataset Information:
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 150 entries, 0 to 149
Data columns (total 6 columns):
 #   Column             Non-Null Count  Dtype  
---  ------             --------------  -----  
 0   sepal length (cm)  150 non-null    float64
 1   sepal width (cm)   150 non-null    float64
 2   petal length (cm)  150 non-null    float64
 3   petal width (cm)   150 non-null    float64
 4   species_id         150 non-null    int32  
 5   species            150 non-null    object 
dtypes: float64(4), int32(1), object(1)
memory usage: 6.6+ KB

---> Summary Statistics:
       sepal length (cm)  sepal width (cm)  petal length (cm)  petal width (cm)  species_id
count         150.000000        150.000000         150.000000        150.000000  150.000000
mean            5.843333          3.057333           3.758000          1.199333    1.000000
std             0.828066          0.435866           1.765298          0.762238    0.819232
min             4.300000          2.000000           1.000000          0.100000    0.000000
25%             5.100000          2.800000           1.600000          0.300000    0.000000
50%             5.800000          3.000000           4.350000          1.300000    1.000000
75%             6.400000          3.300000           5.100000          1.800000    2.000000
max             7.900000          4.400000           6.900000          2.500000    2.000000

---> Missing Values Check:
sepal length (cm)    0
sepal width (cm)     0
petal length (cm)    0
petal width (cm)     0
species_id           0
species              0
dtype: int64

---> Class Distribution (Species Count):
species
setosa        50
versicolor    50
virginica     50
Name: count, dtype: int64

======================================================================
 SECTION 3: EXPLORATORY DATA ANALYSIS (EDA) 
======================================================================

---> EDA Summary & Observations:
1. Relationship Pairplot: A pairwise scatter plot helps visualize how features
   cluster and separate. Petal length and petal width show highly distinct clusters,
   making them excellent indicators for separating 'setosa' from the other species.
2. Correlation Heatmap: Strong positive correlation is observed between Petal Length
   and Petal Width (approx. 0.96). Sepal Length also correlates strongly with both
   petal measurements. Sepal Width shows weak or slightly negative correlations with
   other variables.

======================================================================
 SECTION 4: DATA PREPARATION 
======================================================================
Total features size: (150, 4)
Training features size: (120, 4)
Testing features size: (30, 4)
Data split verified successfully.

======================================================================
 SECTION 5: BUILDING THE PRIMARY DECISION TREE MODEL 
======================================================================
DecisionTree Classifier trained successfully.
Test dataset predictions complete.

======================================================================
 SECTION 6: MODEL EVALUATION & METRICS EXPLANATIONS 
======================================================================

---> Model Accuracy Score: 0.9667 (96.67%)

---> Confusion Matrix:
[[10  0  0]
 [ 0  9  1]
 [ 0  0 10]]

---> Classification Report:
              precision    recall  f1-score   support

      setosa       1.00      1.00      1.00        10
  versicolor       1.00      0.90      0.95        10
   virginica       0.91      1.00      0.95        10

    accuracy                           0.97        30
   macro avg       0.97      0.97      0.97        30
weighted avg       0.97      0.97      0.97        30

----------------------------------------------------------------------
METRIC EXPLANATIONS FOR BEGINNERS:
...

======================================================================
 SECTION 12 (BONUS): KNN MODEL & PERFORMANCE COMPARISON 
======================================================================
KNN Classifier trained successfully.

---> Model Comparison:
 - Decision Tree Accuracy: 96.67%
 - K-Nearest Neighbors (KNN) Accuracy: 96.67%

Result: Both models performed equally well with 96.67% accuracy!

======================================================================
 SECTION 7: PREDICT NEW SAMPLES (INTERACTIVE USER INPUT) 
======================================================================
Let's test our models on custom data! Please enter the features below.
Typical values: Sepal: 4.0-8.0cm (L), 2.0-4.5cm (W) | Petal: 1.0-7.0cm (L), 0.1-2.5cm (W)
----------------------------------------------------------------------
Enter Sepal Length (in cm): 5.1
Enter Sepal Width (in cm):  3.5
Enter Petal Length (in cm): 1.4
Enter Petal Width (in cm):  0.2
----------------------------------------------------------------------
FINAL PREDICTIONS:
 -> [Primary Model] Decision Tree predicts species: SETOSA
 -> [Bonus Model]   K-Nearest Neighbors predicts species: SETOSA
======================================================================

======================================================================
 SECTION 8: GENERATING VISUALIZATIONS 
======================================================================
Generating and saving plots. Close each popup plot window to continue...
 - Saved 'dataset_pairplot.png'
 - Saved 'confusion_matrix.png'
 - Saved 'feature_importance.png'
 - Saved 'correlation_heatmap.png'

All visualizations saved successfully in the directory!
Script execution complete. Feel free to re-run or study the explanations below.
======================================================================
"""
