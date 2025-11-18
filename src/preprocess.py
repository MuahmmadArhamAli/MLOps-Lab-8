import pandas as pd
import numpy as np
import yaml
import os
from sklearn.model_selection import train_test_split

# Load parameters
with open('params.yaml', 'r') as f:
    params = yaml.safe_load(f)

# Create sample data
def create_sample_data():
    np.random.seed(42)
    n_samples = 1000
    
    data = {
        'bedrooms': np.random.randint(1, 6, n_samples),
        'bathrooms': np.random.randint(1, 4, n_samples),
        'area': np.random.randint(500, 5000, n_samples),
        'location': np.random.randint(1, 10, n_samples),
        'price': np.random.randint(500000, 5000000, n_samples)
    }
    
    df = pd.DataFrame(data)
    return df

# Load or create data
if not os.path.exists(params['data']['dataset_path']):
    os.makedirs('data', exist_ok=True)
    df = create_sample_data()
    df.to_csv(params['data']['dataset_path'], index=False)
    print("Sample data created!")
else:
    df = pd.read_csv(params['data']['dataset_path'])

# Preprocess data
X = df[params['preprocessing']['features']]
y = df[params['preprocessing']['target']]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=params['data']['test_size'], 
    random_state=params['data']['random_state']
)

# Save processed data
os.makedirs('data/processed', exist_ok=True)
X_train.to_csv('data/processed/X_train.csv', index=False)
X_test.to_csv('data/processed/X_test.csv', index=False)
y_train.to_csv('data/processed/y_train.csv', index=False)
y_test.to_csv('data/processed/y_test.csv', index=False)

print("Preprocessing completed!")