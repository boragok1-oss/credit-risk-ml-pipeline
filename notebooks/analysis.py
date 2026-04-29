# -*- coding: utf-8 -*-
"""
Created on Sat Mar 28 22:41:41 2026

@author: borag
"""

#importing the libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os


#Importing Files
os.getcwd()
os.chdir("C:\\Project")
df = pd.read_csv("default_of_credit_card_clients.csv", header=1)



# EXPLOTARY DATA ANALYSIS (EDA)
print(f"Shape: {df.shape}")

print(f"Columns: {df.columns}")

print(f"Data Info: {df.info()}")

#Checking the Data types
print("Data Types: {df.dtypes}")


df = df.drop('ID', axis=1)

# Converting Categorical Data types
df['SEX'] = df['SEX'].astype('category')


print(df['MARRIAGE'].value_counts().sort_index())
df['MARRIAGE'] = df['MARRIAGE'].replace({0: 3})
df['MARRIAGE'] = df['MARRIAGE'].astype('category')
print(df['MARRIAGE'].value_counts().sort_index())


#CONVERTING "EDUCATION" COLUMN AS ORDINAL

print(df['EDUCATION'].value_counts().sort_index())
#DEFINING THE VARIABLES ABOVE FOR AS "4" IN EDUCATION COLUMN
df['EDUCATION'] = df['EDUCATION'].replace({0: 4, 5: 4, 6: 4})
print(df['EDUCATION'].value_counts().sort_index())

from sklearn.preprocessing import OrdinalEncoder
df['EDUCATION'] = OrdinalEncoder(categories=[[1, 2, 3, 4, 5, 6]]).fit_transform(df[['EDUCATION']])


#CONTROLLING IF THERE IS ANY MISSING DATA
df[df.columns].isnull().sum()
#THERE IS NO MISSING VALUE

target = df['default payment next month'].value_counts()
print(target)
print(f"\nDefault Rate: %{target[1]/len(df)*100:.1f}")


# VISUALIZING DEFAULT DISTRIBUTION
plt.figure(figsize=(6,4))
sns.countplot(x='default payment next month', data=df, color='red')
plt.title('Default Distribution (0=No, 1=Yes)')
plt.xlabel('Default')
plt.ylabel('Number of Customers')
plt.tight_layout()
plt.show()



#VISUALIZING DEMOGRAHIC DISTRIBUTION
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# Sex
sns.countplot(x='SEX', hue='default payment next month', data=df, ax=axes[0], palette='summer')
axes[0].set_title('Default by Sex')
axes[0].set_xticklabels(['Male', 'Female'])
axes[0].legend(['No Default', 'Default'])

# Education
sns.countplot(x='EDUCATION', hue='default payment next month', data=df, ax=axes[1], palette='autumn')
axes[1].set_title('Default by Education')
axes[1].set_xticklabels(['Graduate', 'University', 'High School', 'Other'])
axes[1].legend(['No Default', 'Default'])

# Marriage
sns.countplot(x='MARRIAGE', hue='default payment next month', data=df, ax=axes[2], palette='winter')
axes[2].set_title('Default by Marital Status')
axes[2].set_xticklabels(['Married', 'Single', 'Other'])
axes[2].legend(['No Default', 'Default'])

plt.tight_layout()
plt.show()


#Age & Credit Limit Distribution
fig, axes = plt.subplots(1, 2, figsize=(14, 4))

# Age distribution
sns.histplot(data=df, x='AGE', hue='default payment next month',
             bins=30, ax=axes[0], palette='Set2', kde=True)
axes[0].set_title('Default Distribution by Age')
axes[0].legend(['No Default', 'Default'])

# Credit limit by default
sns.boxplot(x='default payment next month', y='LIMIT_BAL',
            data=df, ax=axes[1], palette='Set2')
axes[1].set_title('Credit Limit by Default Status')
axes[1].set_xticklabels(['No Default', 'Default'])

plt.tight_layout()
plt.show()



#Correlation Heat Map

plt.figure(figsize=(14, 10))
corr = df.corr(numeric_only=True)
sns.heatmap(corr, annot=False, cmap='coolwarm', center=0, linewidths=0.5)
plt.title('Correlation Matrix')
plt.tight_layout()
plt.show()

# Hypothesis 
# H₀ (Null Hypothesis): There is no significant correlation between the independent variables and the probability of default.
# H₁ (Alternative Hypothesis): At least one independent variable has a significant correlation with the probability of default.


from scipy.stats import spearmanr

df.drop(columns='default payment next month').apply(
    lambda col: spearmanr(col, df['default payment next month'])
).T.set_axis(['Correlation', 'P-Value'], axis=1).round(3)

#DATA CLEANING

print("Missing values:")
print(df.isnull().sum())

print(f"\nDuplicate rows: {df.duplicated().sum()}")

#Cleaning the Duplicate Rows

df = df.drop_duplicates()
print(f"Rows After Removing Duplicates: {len(df)}")


#Average payment delay over 6 months
df['AVG_PAY_DELAY'] = df[['PAY_0','PAY_2','PAY_3','PAY_4','PAY_5','PAY_6']].mean(axis=1)

#Total Amount Paid over 6 months
df['TOTAL_PAY_AMT'] = df[['PAY_AMT1','PAY_AMT1','PAY_AMT2','PAY_AMT3','PAY_AMT4','PAY_AMT5','PAY_AMT6']].sum(axis=1)

#Credit utilization ratio
df['UTIL_RATIO'] = df['BILL_AMT1'] / (df['LIMIT_BAL'] + 1)

print(df[['AVG_PAY_DELAY', 'TOTAL_PAY_AMT', 'UTIL_RATIO']].describe())


#Assigning test and train data
from sklearn.model_selection import train_test_split

X = df.drop('default payment next month', axis=1)

y = df['default payment next month']

X.head()

y.head()

# Split the dataset into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Training set: {X_train.shape}")
print(f"Test set: {X_test.shape}")
print(f"\nClass distribution in training set:")
print(y_train.value_counts(normalize=True).round(3))



from imblearn.over_sampling import SMOTE

smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train_scaled, y_train)

print(f"Before SMOTE: {y_train.value_counts().to_dict()}")
print(f"After SMOTE: {pd.Series(y_train_smote).value_counts().to_dict()}")



#CLASSIFICATION MODELS
from sklearn.linear_model import LogisticRegression
from sklearn import metrics

logreg = LogisticRegression(random_state=42, max_iter=1000)
logreg.fit(X_train_smote, y_train_smote)

y_train_pred = logreg.predict(X_train_smote)

# Confusion Matrix
train_cm = metrics.confusion_matrix(y_train_smote, y_train_pred)
plt.figure(figsize=(7,5))
train_cm_plot = sns.heatmap(train_cm, annot=True, fmt='d', cmap="YlGnBu")
train_cm_plot.set_title('Logistic Regression Confusion Matrix (Train Data)')
train_cm_plot.set_xlabel('Predicted Labels')
train_cm_plot.set_ylabel('Actual Labels')
train_cm_plot.xaxis.set_ticklabels(['No Default', 'Default'])
train_cm_plot.yaxis.set_ticklabels(['No Default', 'Default'])
plt.show()

# Classification Report
print(metrics.classification_report(y_train_smote, y_train_pred))
print(f"ROC-AUC: {metrics.roc_auc_score(y_train_smote, y_train_pred):.3f}")






y_test_pred = logreg.predict(X_test_scaled)

# Confusion Matrix
test_cm = metrics.confusion_matrix(y_test, y_test_pred)
plt.figure(figsize=(7,5))
test_cm_plot = sns.heatmap(test_cm, annot=True, fmt='d', cmap="YlGnBu")
test_cm_plot.set_title('Logistic Regression Confusion Matrix (Test Data)')
test_cm_plot.set_xlabel('Predicted Labels')
test_cm_plot.set_ylabel('Actual Labels')
test_cm_plot.xaxis.set_ticklabels(['No Default', 'Default'])
test_cm_plot.yaxis.set_ticklabels(['No Default', 'Default'])
plt.show()

# Classification Report
print(metrics.classification_report(y_test, y_test_pred))
print(f"ROC-AUC: {metrics.roc_auc_score(y_test, y_test_pred):.3f}")








#Decision Tree

from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report, confusion_matrix

print("\n--- DECISION TREE MODEL")
dt_model = DecisionTreeClassifier(max_depth=4, random_state=42)
dt_model.fit(X_train_smote, y_train_smote)
y_pred_dt = dt_model.predict(X_test_scaled)

print("Decision Tree Accuracy:", accuracy_score(y_test, y_pred_dt))
print(classification_report(y_test, y_pred_dt, target_names=['No Default', 'Default']))

# Visualizing the Decision Tree
plt.figure(figsize=(20,10))
plot_tree(dt_model,
          feature_names=X.columns,
          class_names=['No Default', 'Default'],
          filled=True, rounded=True, fontsize=10)
plt.title("Credit Risk Decision Tree")
plt.show()

# Confusion Matrix
plt.figure(figsize=(7,5))
sns.heatmap(confusion_matrix(y_test, y_pred_dt), annot=True, fmt='g', cmap='YlGnBu')
plt.title('Decision Tree Confusion Matrix')
plt.ylabel('Actual Labels')
plt.xlabel('Predicted Labels')
plt.xticks([0.5, 1.5], ['No Default', 'Default'])
plt.yticks([0.5, 1.5], ['No Default', 'Default'])
plt.show()

print(f"Decision Tree ROC-AUC: {metrics.roc_auc_score(y_test, y_pred_dt):.3f}")












#Random Forest
from sklearn.ensemble import RandomForestClassifier


rf = RandomForestClassifier(
    random_state=42, 
    n_estimators=100,
    max_depth=10,          # ağaç derinliğini sınırla
    min_samples_leaf=10,   # her yaprakta minimum 10 örnek olsun
    max_features='sqrt'    # her split'te rastgele feature seç
)

rf.fit(X_train_smote, y_train_smote)

y_train_pred_rf = rf.predict(X_train_smote)
print("=== Random Forest - Train ===")
print(f"ROC-AUC: {metrics.roc_auc_score(y_train_smote, y_train_pred_rf):.3f}")

y_test_pred_rf = rf.predict(X_test_scaled)
print("=== Random Forest - Test ===")
print(metrics.classification_report(y_test, y_test_pred_rf))
print(f"ROC-AUC: {metrics.roc_auc_score(y_test, y_test_pred_rf):.3f}")



#XGBOOST


from xgboost import XGBClassifier

xgb = XGBClassifier(
    random_state=42,
    eval_metric='logloss',
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8
)

xgb.fit(X_train_smote, y_train_smote)

y_pred_xgb = xgb.predict(X_test_scaled)

print("=== XGBoost - Test ===")
print(classification_report(y_test, y_pred_xgb, target_names=['No Default', 'Default']))
print(f"ROC-AUC: {metrics.roc_auc_score(y_test, y_pred_xgb):.3f}")

# Confusion Matrix
plt.figure(figsize=(7,5))
sns.heatmap(confusion_matrix(y_test, y_pred_xgb), annot=True, fmt='g', cmap='YlGnBu')
plt.title('XGBoost Confusion Matrix')
plt.ylabel('Actual Labels')
plt.xlabel('Predicted Labels')
plt.xticks([0.5, 1.5], ['No Default', 'Default'])
plt.yticks([0.5, 1.5], ['No Default', 'Default'])
plt.show()



lr_pred = logreg.predict(X_test_scaled)



results = {
    'Model': ['Logistic Regression', 'Decision Tree', 'Random Forest', 'XGBoost'],
    'Accuracy': [
        accuracy_score(y_test, lr_pred),
        accuracy_score(y_test, y_pred_dt),
        accuracy_score(y_test, y_test_pred_rf),
        accuracy_score(y_test, y_pred_xgb)
    ],
    'ROC-AUC': [
        metrics.roc_auc_score(y_test, lr_pred),
        metrics.roc_auc_score(y_test, y_pred_dt),
        metrics.roc_auc_score(y_test, y_test_pred_rf),
        metrics.roc_auc_score(y_test, y_pred_xgb)
    ],
    'Default Recall': [
        metrics.recall_score(y_test, lr_pred, pos_label=1),
        metrics.recall_score(y_test, y_pred_dt, pos_label=1),
        metrics.recall_score(y_test, y_test_pred_rf, pos_label=1),
        metrics.recall_score(y_test, y_pred_xgb, pos_label=1)
    ]
}

results_df = pd.DataFrame(results).sort_values('ROC-AUC', ascending=False)
print(results_df.round(3).to_string(index=False))

#BEST RESULT IS ON RANDOM FOREST

# Random Forest feature importance
feature_importance = pd.Series(
    rf.feature_importances_, 
    index=X.columns
).sort_values(ascending=False)

plt.figure(figsize=(10, 8))
sns.barplot(x=feature_importance.values, y=feature_importance.index, palette='YlGnBu_r')
plt.title('Random Forest - Feature Importance')
plt.xlabel('Importance Score')
plt.tight_layout()
plt.show()

print(feature_importance.round(3))


from sklearn.metrics import roc_curve, auc

plt.figure(figsize=(10, 6))

models = {
    'Logistic Regression': logreg.predict_proba(X_test_scaled)[:,1],
    'Decision Tree': dt_model.predict_proba(X_test_scaled)[:,1],
    'Random Forest': rf.predict_proba(X_test_scaled)[:,1],
    'XGBoost': xgb.predict_proba(X_test_scaled)[:,1]
}


for name, pred in models.items():
    fpr, tpr, _ = roc_curve(y_test, pred)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f'{name} (AUC = {roc_auc:.3f})')

plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve - Model Comparison')
plt.legend(loc='lower right')
plt.tight_layout()
plt.show()



from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

X_reg = df.drop(['default payment next month', 'LIMIT_BAL'], axis=1)
y_reg = df['LIMIT_BAL']

X_reg_train, X_reg_test, y_reg_train, y_reg_test = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)

X_reg_train_scaled = scaler.fit_transform(X_reg_train)
X_reg_test_scaled = scaler.transform(X_reg_test)

lr_reg = LinearRegression()
lr_reg.fit(X_reg_train_scaled, y_reg_train)
y_pred_lr_reg = lr_reg.predict(X_reg_test_scaled)

ridge = Ridge(alpha=1.0)
ridge.fit(X_reg_train_scaled, y_reg_train)
y_pred_ridge = ridge.predict(X_reg_test_scaled)

print("=== Linear Regression ===")
print(f"R² Score:  {r2_score(y_reg_test, y_pred_lr_reg):.3f}")
print(f"RMSE: {np.sqrt(mean_squared_error(y_reg_test, y_pred_lr_reg)):,.0f}")

print("\n=== Ridge Regression ===")
print(f"R² Score:  {r2_score(y_reg_test, y_pred_ridge):.3f}")
print(f"RMSE: {np.sqrt(mean_squared_error(y_reg_test, y_pred_ridge)):,.0f}")


plt.figure(figsize=(10, 6))
plt.scatter(y_reg_test, y_pred_lr_reg, alpha=0.3, color='steelblue', s=10)
plt.plot([y_reg_test.min(), y_reg_test.max()], 
         [y_reg_test.min(), y_reg_test.max()], 
         'r--', linewidth=2, label='Perfect Prediction')
plt.xlabel('Actual Credit Limit')
plt.ylabel('Predicted Credit Limit')
plt.title('Linear Regression - Actual vs Predicted Credit Limit')
plt.legend()
plt.tight_layout()
plt.show()



from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Use most important features for clustering
cluster_features = ['LIMIT_BAL', 'AVG_PAY_DELAY', 'TOTAL_PAY_AMT', 
                    'UTIL_RATIO', 'AGE']

X_cluster = df[cluster_features]

scaler_cluster = StandardScaler()
X_cluster_scaled = scaler_cluster.fit_transform(X_cluster)

# Find optimal k with Elbow Method
inertia = []
K = range(2, 11)

for k in K:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_cluster_scaled)
    inertia.append(kmeans.inertia_)

plt.figure(figsize=(10, 5))
plt.plot(K, inertia, marker='o', color='steelblue')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inertia')
plt.title('Elbow Method - Optimal Number of Clusters')
plt.tight_layout()
plt.show()





# Apply K-Means with k=3
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X_cluster_scaled)

# Analyze clusters
cluster_summary = df.groupby('Cluster')[cluster_features + ['default payment next month']].mean().round(2)
print(cluster_summary)

# Visualize clusters
plt.figure(figsize=(10, 6))
scatter = plt.scatter(df['LIMIT_BAL'], df['AVG_PAY_DELAY'], 
                      c=df['Cluster'], cmap='Set2', alpha=0.3, s=10)
plt.colorbar(scatter, label='Cluster')
plt.xlabel('Credit Limit')
plt.ylabel('Average Payment Delay')
plt.title('K-Means Clustering - Credit Risk Segments')
plt.tight_layout()
plt.show()


print(cluster_summary)




df['Risk Segment'] = df['Cluster'].map({
    0: 'Medium Risk',
    1: 'High Risk',
    2: 'Low Risk'
})

print(df['Risk Segment'].value_counts())

