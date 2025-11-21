import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay, classification_report

# Try to load iris.csv if present, otherwise fall back to sklearn's dataset
if os.path.exists("iris.csv"):
    df = pd.read_csv("iris.csv")
    # assume last column is target if numeric or named 'target'
    if 'target' in df.columns:
        X = df.drop(columns=['target'])
        y = df['target']
    else:
        X = df.iloc[:, :-1]
        y = df.iloc[:, -1]
else:
    data = load_iris()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name='target')

# Use only first two features for decision boundary visualization
X2 = X.iloc[:, :2].copy()

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X2_train, X2_test, y2_train, y2_test = train_test_split(X2, y, test_size=0.2, random_state=42, stratify=y)

# Normalize features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
X2_train_scaled = scaler.fit_transform(X2_train)
X2_test_scaled = scaler.transform(X2_test)

# Grid search for best K (odd values 1..19)
param_grid = {'n_neighbors': list(range(1, 20, 2))}
knn = KNeighborsClassifier()
grid = GridSearchCV(knn, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
grid.fit(X_train_scaled, y_train)

best_k = grid.best_params_['n_neighbors']
best_score_cv = grid.best_score_
print(f"Best K (CV): {best_k}, CV Accuracy: {best_score_cv:.4f}")

# Train KNN with best K
model = KNeighborsClassifier(n_neighbors=best_k)
model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)
acc = accuracy_score(y_test, y_pred)
print(f"Test Accuracy (best K={best_k}): {acc:.4f}")
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()
plt.title(f'Confusion Matrix (K={best_k})')
plt.savefig('confusion_matrix.png')
plt.close()

# Cross-validation on the final model
cv_scores = cross_val_score(model, np.vstack((X_train_scaled, X_test_scaled)), np.hstack((y_train, y_test)), cv=5)
print(f"Cross-validation scores: {cv_scores}")
print(f"Cross-validation mean: {cv_scores.mean():.4f}")

# Decision boundary visualization using first two features
h = 0.02  # step size in the mesh
X_vis = X2.values
y_vis = y.values
# Use scaler fitted on 2-feature subset
scaler2 = StandardScaler()
X_vis_scaled = scaler2.fit_transform(X_vis)
model2 = KNeighborsClassifier(n_neighbors=best_k)
model2.fit(X_vis_scaled, y_vis)

x_min, x_max = X_vis_scaled[:, 0].min() - 1, X_vis_scaled[:, 0].max() + 1
y_min, y_max = X_vis_scaled[:, 1].min() - 1, X_vis_scaled[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
Z = model2.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

plt.figure(figsize=(8, 6))
plt.contourf(xx, yy, Z, alpha=0.3)
scatter = plt.scatter(X_vis_scaled[:, 0], X_vis_scaled[:, 1], c=y_vis, edgecolor='k')
plt.xlabel(X2.columns[0])
plt.ylabel(X2.columns[1])
plt.title(f'Decision Boundary (first 2 features) - K={best_k}')
plt.legend(handles=scatter.legend_elements()[0], labels=np.unique(y_vis).tolist(), title='Class')
plt.savefig('decision_boundary.png')
plt.close()

print("Saved: confusion_matrix.png and decision_boundary.png")
