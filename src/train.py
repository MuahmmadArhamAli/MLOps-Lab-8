import pandas as pd
import yaml
import json
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Load parameters
with open('params.yaml', 'r') as f:
    params = yaml.safe_load(f)

# Load processed data
X_train = pd.read_csv('data/processed/X_train.csv')
X_test = pd.read_csv('data/processed/X_test.csv')
y_train = pd.read_csv('data/processed/y_train.csv')
y_test = pd.read_csv('data/processed/y_test.csv')

# Train model
model = RandomForestRegressor(**params['model']['params'])
model.fit(X_train, y_train.values.ravel())

# Make predictions
y_pred = model.predict(X_test)

# Calculate metrics
metrics = {
    'mae': mean_absolute_error(y_test, y_pred),
    'r2_score': r2_score(y_test, y_pred)
}

# Save model and metrics
os.makedirs('models', exist_ok=True)
joblib.dump(model, 'models/model.pkl')

with open('metrics.json', 'w') as f:
    json.dump(metrics, f, indent=2)

print("Training completed!")
print(f"Metrics: {metrics}")