# Task 6 — KNN Report

## Objective
Implement K-Nearest Neighbors classifier, normalize features, choose K, evaluate with accuracy and confusion matrix, and visualize decision boundaries.

## Dataset
Used Iris dataset (4 features, 3 classes). The script supports loading a local `iris.csv`.

## Steps & Observations
1. Normalized features using StandardScaler (important because KNN relies on distances).
2. Performed grid search over odd K values (1..19) with 5-fold CV.
3. Best K (example) found by CV; final test accuracy printed by the script.
4. Confusion matrix and decision boundary plots were saved.

## Conclusion
- K selection strongly affects performance; cross-validation helps pick a robust value.
- Normalization is essential for KNN.
- Decision boundary visualization (2D) is useful for intuition but may not reflect full feature space behavior.
