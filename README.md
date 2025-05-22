import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import random
import time

# 1. Generate Synthetic Data
def generate_synthetic_data(n_samples=1000):
    np.random.seed(42)
    temperature = np.random.normal(70, 10, n_samples)
    vibration = np.random.normal(3, 1, n_samples)
    current = np.random.normal(10, 2, n_samples)

    # Simple failure condition: high vibration + high temperature
    failure = ((temperature > 85) & (vibration > 4)).astype(int)

    df = pd.DataFrame({
        'temperature': temperature,
        'vibration': vibration,
        'current': current,
        'failure': failure
    })

    return df

# 2. Train Model
def train_model(df):
    X = df[['temperature', 'vibration', 'current']]
    y = df['failure']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    print("Model Accuracy:", accuracy_score(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    return clf

# 3. Simulate Real-time Monitoring
def simulate_real_time_monitoring(model, n_iterations=20, delay=1.0):
    print("\n--- Real-Time Monitoring Simulation ---")
    for i in range(n_iterations):
        temp = np.random.normal(70, 10)
        vib = np.random.normal(3, 1)
        curr = np.random.normal(10, 2)

        features = np.array([[temp, vib, curr]])
        prediction = model.predict(features)[0]
        status = "FAILURE RISK" if prediction == 1 else "NORMAL"

        print(f"[{i+1}] Temp: {temp:.2f}°C | Vib: {vib:.2f}mm/s | Curr: {curr:.2f}A => Status: {status}")
        time.sleep(delay)

# Run the simulation
if __name__ == "__main__":
    data = generate_synthetic_data()
    model = train_model(data)
    simulate_real_time_monitoring(model)
