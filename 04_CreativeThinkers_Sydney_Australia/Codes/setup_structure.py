import os

# Define main project path
base_path = r"C:\Studies\Machine Learning\FA 2"

# Define folder structure
folders = [
    "data",
    "notebooks",
    "visuals",
    "reports",
    "utils"
]

# Create main directories
for folder in folders:
    os.makedirs(os.path.join(base_path, folder), exist_ok=True)

# Optional: create sub-notebooks for each phase
notebook_names = [
    "01_data_preprocessing.ipynb",
    "02_regression_model.ipynb",
    "03_classification_model.ipynb",
    "04_model_comparison.ipynb"
]

for nb in notebook_names:
    open(os.path.join(base_path, "notebooks", nb), 'a').close()

# Optional: create placeholder files for utils
utils_files = [
    "preprocessing.py",
    "model_helpers.py"
]

for file in utils_files:
    open(os.path.join(base_path, "utils", file), 'a').close()

# Create main notebook
open(os.path.join(base_path, "main.ipynb"), 'a').close()

print("✅ Project structure created successfully!")
