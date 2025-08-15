from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay,f1_score,balanced_accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
import pandas as pd
import matplotlib.pyplot as plt

class RoadClassModel:
    def __init__(self, model, model_name, preprocessor):
        self.model = model
        self.model_name = model_name
        self.preprocessor = preprocessor
        self.pipeline = Pipeline([
            ("preprocessing", self.preprocessor),
            ("classifier", self.model)
        ])
        self.best_model = None
    
    def train(self, X_train, X_test, y_train, y_test, index=0):
        print(f"Training {self.model_name}")
        print("***************************************************************")

        self.pipeline.fit(X_train, y_train)
        y_pred = self.pipeline.predict(X_test)

        # Classification report
        print(f"\n Classification Report for {self.model_name}:\n")
        print(classification_report(y_test, y_pred))

        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred, labels=self.pipeline.classes_)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=self.pipeline.classes_)
        disp.plot(cmap="Blues", xticks_rotation=45)
        plt.title(f"Confusion Matrix: {self.model_name}")
        plt.show()

         # Accuracy Metrics
        train_acc = self.pipeline.score(X_train, y_train)
        test_acc = self.pipeline.score(X_test, y_test)
        f1_macro = f1_score(y_test, y_pred, average='macro')
        balanced_acc = balanced_accuracy_score(y_test, y_pred)
    
        # Results DataFrame
        results_df = pd.DataFrame({
            "Model": [self.model_name],
            "Train Accuracy": [train_acc],
            "Test Accuracy": [test_acc],
            "F1 Macro": [f1_macro],
            "Balanced Accuracy": [balanced_acc]
        }, index=[index])
    
        return self.pipeline, results_df

    def tune(self, X_train, y_train, X_test, y_test, param_grid, index=0):
        print(f"Hyperparameter Tuning: {self.model_name}")
    
        # Multiple metrics but refit with f1_macro
        scoring = {
            "f1_macro": "f1_macro",
            "accuracy": "accuracy",
            "balanced_accuracy": "balanced_accuracy"
        }
    
        grid_search = GridSearchCV(
            self.pipeline,
            param_grid=param_grid,
            scoring=scoring,
            refit="f1_macro",  # best model chosen using f1_macro
            cv=5,
            n_jobs=-1
        )
        grid_search.fit(X_train, y_train)
        self.best_model = grid_search.best_estimator_
    
        print(f"\nBest Params for {self.model_name}: {grid_search.best_params_}")
        print(f"Best f1_macro (CV score): {grid_search.best_score_:.4f}")
    
        # Evaluate tuned model
        y_pred = self.best_model.predict(X_test)
        train_acc = self.best_model.score(X_train, y_train)
        test_acc = self.best_model.score(X_test, y_test)
        f1_macro = f1_score(y_test, y_pred, average="macro")
        balanced_acc = balanced_accuracy_score(y_test, y_pred)
    
        # Create results DataFrame
        results_df = pd.DataFrame({
            "Model": [self.model_name],
            "Train Accuracy": [train_acc],
            "Test Accuracy": [test_acc],
            "F1 Macro": [f1_macro],
            "Balanced Accuracy": [balanced_acc]
        }, index=[index])
    
        return grid_search, results_df


    def evaluate_best_model(self, X_test, y_test):
        print(f"\n Evaluation of Tuned {self.model_name}:\n")
        y_pred = self.best_model.predict(X_test)
    
        print(classification_report(y_test, y_pred))
    
        cm = confusion_matrix(y_test, y_pred, labels=self.best_model.classes_)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=self.best_model.classes_)
        disp.plot(cmap="Purples", xticks_rotation=45)
        plt.title(f"Tuned Confusion Matrix: {self.model_name}")
        plt.show()