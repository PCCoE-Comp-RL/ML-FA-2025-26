# --- utils/model_helpers.py ---
import os
import joblib
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import make_scorer, f1_score

# --- Constants ---
# Use relative path to go up one level from 'utils' to the root, then to 'models'
MODEL_SAVE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'models'))
os.makedirs(MODEL_SAVE_DIR, exist_ok=True) # Ensure directory exists

# --- Model Training ---
def train_classification_model(X_train, y_train, model_type='random_forest', tune_params=True, random_state=42):
    """
    Trains a specified classification model, optionally tunes hyperparameters using F1 score.

    Returns:
        Trained model object (best estimator if tuned).
    """
    print(f"\nTraining {model_type.replace('_', ' ').title()} model...")

    models = {
        'decision_tree': DecisionTreeClassifier(random_state=random_state),
        'naive_bayes': GaussianNB(),
        'svm': SVC(random_state=random_state, probability=True),
        'random_forest': RandomForestClassifier(random_state=random_state)
    }
    param_grids = {
        'decision_tree': {
            'max_depth': [5, 10, 20, None],
            'min_samples_leaf': [1, 2, 5],
            'criterion': ['gini', 'entropy']
        },
        'svm': {
            'C': [0.1, 1, 10], 'kernel': ['rbf'], 'gamma': ['scale', 'auto']
        },
        'random_forest': {
            'n_estimators': [50, 100, 200], 'max_depth': [10, 20, None], 'min_samples_leaf': [1, 2, 4]
        },
        'naive_bayes': {}
    }

    model = models.get(model_type)
    if model is None:
        raise ValueError(f"Unknown model_type: {model_type}. Choose from {list(models.keys())}")

    if tune_params and model_type != 'naive_bayes':
        print("Performing GridSearchCV (optimizing for F1-score)...")
        param_grid = param_grids[model_type]
        f1_scorer = make_scorer(f1_score)
        cv_folds = 3 if model_type == 'svm' else 5

        grid_search = GridSearchCV(
            estimator=model, param_grid=param_grid, cv=cv_folds,
            scoring=f1_scorer, n_jobs=-1, verbose=1
        )
        grid_search.fit(X_train, y_train)
        print(f"Best Params: {grid_search.best_params_}")
        print(f"Best F1 Score (CV): {grid_search.best_score_:.4f}")
        best_model = grid_search.best_estimator_
    else:
        model.fit(X_train, y_train)
        best_model = model

    print(f"{model_type.replace('_', ' ').title()} training complete.")
    return best_model

# --- Model Saving/Loading ---
def save_model(model, model_name="model"):
    """Saves the trained model to the models directory."""
    filepath = os.path.join(MODEL_SAVE_DIR, f"{model_name}.joblib")
    try:
        joblib.dump(model, filepath)
        print(f"Model saved successfully to {filepath}")
        return filepath
    except Exception as e:
        print(f"Error saving model: {e}")
        return None

def load_model(model_name="model"):
    """Loads a saved model from the models directory."""
    filepath = os.path.join(MODEL_SAVE_DIR, f"{model_name}.joblib")
    try:
        model = joblib.load(filepath)
        print(f"Model loaded successfully from {filepath}")
        return model
    except FileNotFoundError:
        print(f"Error: Model file not found at {filepath}")
        return None
    except Exception as e:
        print(f"Error loading model: {e}")
        return None