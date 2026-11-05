============================ PROGRAM 1 =============================

# Install required libraries
!pip install -q numpy pandas scikit-learn joblib mlflow flask pytest pyngrok
# Configure and initialize Git
!git config --global user.email "student@example.com"
!git config --global user.name "MLOps Student"
!git init -q
!git add .
!git commit -m "Initial commit" -q || echo "Nothing to commit yet"
!git log --oneline
# Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.datasets import load_iris
# Load the dataset
iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = pd.Series(iris.target)
# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)
# Create and train a Random Forest model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
# Predict and evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy * 100:.2f}%")

============================ PROGRAM 2 =============================
# Import necessary libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.datasets import load_diabetes
import joblib
# Load dataset
data = load_diabetes()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target)
# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# Initialize and train the model
model = LinearRegression()
model.fit(X_train, y_train)
# Predict and evaluate
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
print(f"Mean Squared Error: {mse}")

# Save the trained model using joblib
joblib.dump(model, 'diabetes_model.joblib')
# Reload to verify saving worked correctly
loaded_model = joblib.load('diabetes_model.joblib')
loaded_y_pred = loaded_model.predict(X_test)
loaded_mse = mean_squared_error(y_test, loaded_y_pred)
print(f"Loaded Model MSE: {loaded_mse}")

%%writefile app.py
from flask import Flask, request, jsonify
import joblib
import numpy as np
app = Flask(__name__)
model = joblib.load('diabetes_model.joblib')
@app.route('/', methods=['GET'])
def home():
    return jsonify({'status': 'API is running'})
@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json(force=True)
    features = np.array(data['features']).reshape(1, -1)
    prediction = model.predict(features)
    return jsonify({'prediction': float(prediction[0])})
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)

# Run the app in a background thread and test it
import threading, time, requests
def run_app():
    from app import app as flask_app
    flask_app.run(host='0.0.0.0', port=5000, use_reloader=False)
threading.Thread(target=run_app, daemon=True).start()
time.sleep(2)
sample_features = X_test.iloc[0].tolist()
response = requests.post('http://127.0.0.1:5000/predict', json={'features': sample_features})
print(response.json())

============================ PROGRAM 3=============================
# test_model.py
import joblib
import numpy as np
def test_model_prediction():
    model = joblib.load('diabetes_model.joblib')
    input_data = np.array(
        [0.02, 0.07, 0.03, 0.02, 0.01, 0.03, 0.01, 0.04, 0.03, 0.01]
    ).reshape(1, -1)
    prediction = model.predict(input_data)
    assert isinstance(prediction[0], (float, np.floating)), \
        f"Expected float but got {type(prediction[0])}"
def test_model_output_shape():
    model = joblib.load('diabetes_model.joblib')
    input_data = np.zeros((5, 10))
    predictions = model.predict(input_data)
    assert predictions.shape == (5,), f"Expected shape (5,) but got {predictions.shape}"
# Run the tests
!pytest test_model.py -v

name: MLOps CI/CD Pipeline
on:
  push:
    branches: [ main ]
  pull_request:
    branches: [ main ]
jobs:
  build-and-test:
    runs-on: ubuntu-latest
    steps:
      - name: Checkout repository
        uses: actions/checkout@v4
      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: '3.11'
      - name: Install dependencies
        run: |
          python -m pip install --upgrade pip
          pip install numpy pandas scikit-learn joblib pytest flask
      - name: Train model
        run: python train.py
      - name: Run unit tests
        run: pytest test_model.py -v
  deploy:
    needs: build-and-test
    runs-on: ubuntu-latest
    if: github.ref == 'refs/heads/main'
    steps:
      - name: Checkout repository
        uses: actions/checkout@v4
      - name: Deploy to cloud platform
        run: |
          echo "Deploying trained model and Flask API..."
          # gcloud run deploy mlops-api --source . --region us-central1
          

============================ PROGRAM 4 =============================
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

# Load dataset
data = load_diabetes()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
mlflow.set_experiment("diabetes-regression")
# Train and log multiple models for comparison
models_to_try = {
    "LinearRegression": LinearRegression(),
    "Ridge(alpha=1.0)": Ridge(alpha=1.0),
    "RandomForest(n_estimators=100)": RandomForestRegressor(n_estimators=100, random_state=42),
}

for name, mdl in models_to_try.items():
    with mlflow.start_run(run_name=name):
        mdl.fit(X_train, y_train)
        y_pred = mdl.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        mlflow.log_param("model_type", name)
        mlflow.log_metric("mse", mse)
        mlflow.sklearn.log_model(mdl, "model")
        print(f"{name}: MSE = {mse:.2f}")

# Launch the MLflow UI and tunnel it with ngrok
import subprocess, time
from pyngrok import ngrok
mlflow_process = subprocess.Popen(["mlflow", "ui", "--port", "5001"])
time.sleep(3)
public_url = ngrok.connect(5001)
print("MLflow UI available at:", public_url)


============================ PROGRAM 5 =============================
import logging
import time
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.datasets import load_diabetes
# Set up logging configuration (console + file)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(), logging.FileHandler('mlops_monitoring.log')]
)

# Load dataset
data = load_diabetes()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the model
model = LinearRegression()
logging.info("Starting model training...")
model.fit(X_train, y_train)
logging.info("Model training completed.")

# Evaluate the model
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
logging.info(f"Mean Squared Error: {mse}")

# Log prediction latency
start_time = time.time()
prediction = model.predict(X_test)
end_time = time.time()
latency = end_time - start_time
logging.info(f"Prediction latency: {latency:.6f} seconds")

# Simple performance-degradation check and alert
MSE_THRESHOLD = 3500.0
if mse > MSE_THRESHOLD:
    logging.warning(f"ALERT: Model MSE {mse:.2f} exceeded threshold {MSE_THRESHOLD}")
else:
    logging.info(f"MSE within acceptable range (threshold={MSE_THRESHOLD}).")

# --- Expose metrics for Prometheus ---
!pip install -q prometheus_client
from prometheus_client import start_http_server, Gauge
MSE_GAUGE = Gauge('model_mse', 'Mean Squared Error of the deployed model')
LATENCY_GAUGE = Gauge('model_prediction_latency_seconds', 'Prediction latency in seconds')
start_http_server(8000)
MSE_GAUGE.set(mse)
LATENCY_GAUGE.set(latency)
print("Metrics exposed at http://127.0.0.1:8000/metrics")
