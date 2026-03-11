# --- utils/preprocessing.py ---
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import os

# --- Constants ---
# Define feature columns explicitly
FEATURE_COLS = [
    'price',
    'minimum_nights',
    'calculated_host_listings_count',
    'latitude',
    'longitude',
    # Add one-hot encoded columns later during processing
]
ROOM_TYPE_COL = 'room_type'
TARGET_COL = 'is_superhost' # Name for the synthetic target

# --- Helper Functions ---
def _handle_missing_values(df):
    """Fills missing values."""
    if 'reviews_per_month' in df.columns:
        df['reviews_per_month'] = df['reviews_per_month'].fillna(0)

    # Use a copy to avoid SettingWithCopyWarning
    df_filled = df.copy()
    feature_cols_present = [col for col in FEATURE_COLS if col in df_filled.columns]

    for col in feature_cols_present:
        if df_filled[col].isnull().any():
            if pd.api.types.is_numeric_dtype(df_filled[col]):
                median_val = df_filled[col].median()
                df_filled.loc[:, col] = df_filled[col].fillna(median_val)
            # Add handling for non-numeric if necessary
    return df_filled

def _create_synthetic_target(df):
    """Creates the 'is_superhost' column."""
    df_target = df.copy()
    if 'number_of_reviews' in df_target.columns and \
       'reviews_per_month' in df_target.columns and \
       'availability_365' in df_target.columns:

        number_of_reviews_median = df_target['number_of_reviews'].median()
        reviews_per_month_median = df_target['reviews_per_month'].median()
        df_target[TARGET_COL] = (
            (df_target['number_of_reviews'] > number_of_reviews_median) &
            (df_target['reviews_per_month'] > reviews_per_month_median) &
            (df_target['availability_365'] < 300) # Example condition
        ).astype(int)
    else:
        print("Warning: Columns needed for target creation not found. Skipping target creation.")
        df_target[TARGET_COL] = 0
    return df_target

def _encode_categorical_features(df):
    """Handles one-hot encoding for room_type."""
    df_encoded = df.copy()
    final_feature_cols = [col for col in FEATURE_COLS if col != ROOM_TYPE_COL and col in df_encoded.columns]

    if ROOM_TYPE_COL in df_encoded.columns:
        room_dummies = pd.get_dummies(df_encoded[ROOM_TYPE_COL], prefix=ROOM_TYPE_COL, drop_first=True, dtype=int)
        df_encoded = pd.concat([df_encoded.drop(columns=[ROOM_TYPE_COL]), room_dummies], axis=1)
        final_feature_cols.extend(room_dummies.columns.tolist())
    else:
         print(f"Warning: Column '{ROOM_TYPE_COL}' not found for encoding.")

    final_feature_cols = [col for col in final_feature_cols if col in df_encoded.columns]
    return df_encoded, final_feature_cols

# --- Main Functions ---
def load_data(filepath):
    """Loads the CSV data."""
    print(f"Loading data from {filepath}...")
    try:
        df = pd.read_csv(filepath)
        print("Data loaded successfully.")
        return df
    except FileNotFoundError:
        print(f"Error: Data file not found at {filepath}")
        return None

def preprocess_pipeline(df):
    """Runs the preprocessing steps."""
    if df is None: return None, None, None
    print("Preprocessing data...")
    df = _handle_missing_values(df)
    df = _create_synthetic_target(df)
    df, final_feature_cols = _encode_categorical_features(df)

    if TARGET_COL not in df.columns:
        print(f"Error: Target column '{TARGET_COL}' not found.")
        return None, None, None
    if not final_feature_cols:
         print(f"Error: No valid feature columns found.")
         return None, None, None

    valid_features = [col for col in final_feature_cols if col in df.columns]
    if not valid_features:
        print("Error: No features remaining after preprocessing.")
        return None, None, None

    X = df[valid_features].copy()
    y = df[TARGET_COL].copy()
    print("Preprocessing complete.")
    return X, y, valid_features

def split_and_scale_data(X, y, test_size=0.2, random_state=42):
    """Splits data and scales features."""
    print(f"Splitting data ({1-test_size:.0%} train / {test_size:.0%} test)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print("Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    X_train = pd.DataFrame(X_train_scaled, columns=X.columns, index=X_train.index)
    X_test = pd.DataFrame(X_test_scaled, columns=X.columns, index=X_test.index)
    print("Data split and scaled.")
    return X_train, X_test, y_train, y_test, scaler