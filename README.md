Decision Tree Baseline: Train DecisionTreeClassifier() with default parameters. Report training and test accuracy. In the README, explain overfitting (high train accuracy but lower test accuracy) and why decision trees are high-variance models.

Controlled Decision Tree: Train DecisionTreeClassifier(max_depth=5, min_samples_split=20, random_state=42). Report train and test accuracy. Explain how max_depth and min_samples_split reduce overfitting and compare with the baseline model.

Gini vs Entropy: Train two decision trees (criterion='gini' and criterion='entropy') with max_depth=5. Report test accuracy. Include formulas: Gini = 1 − Σ(pi²) and Entropy = −Σ(pi log₂(pi)), and explain that Gini = 0 means a pure node.

Random Forest & Gradient Boosting: Train RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42) and GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42). Report training accuracy, test accuracy, ROC-AUC, and the top 5 feature importances. Explain bagging and feature importance. Perform feature ablation by removing the 5 least important features and compare ROC-AUC.

Cross-Validation: Use cross_val_score() with StratifiedKFold(n_splits=5, shuffle=True, random_state=42) and scoring='roc_auc' for Logistic Regression, Controlled Decision Tree, Random Forest, and Gradient Boosting. Report mean and standard deviation of ROC-AUC.

GridSearchCV: Create a pipeline with SimpleImputer, StandardScaler, and RandomForestClassifier. Use parameter grid: n_estimators=[50,100,200], max_depth=[5,10,None], and min_samples_leaf=[1,5]. Print best_params_ and best_score_.

Learning Curve: Train the best model on 20%, 40%, 60%, 80%, and 100% of the training data. Report Train AUC and Test AUC, and explain whether performance improves with more data.

Model Serialization: Save the best model using joblib.dump(best_pipeline, "best_model.pkl"), reload it with joblib.load(), and test predictions on sample data.

README Summary: Create a comparison table (Model, CV Mean AUC, CV Std AUC, Test AUC) and recommend the best-performing model with a brief justification.
