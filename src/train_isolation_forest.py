import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib

# Load dataset
df = pd.read_csv("data/creditcard.csv")

# Features
X = df.drop("Class", axis=1)
y = df["Class"]

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = IsolationForest(
    n_estimators=100,
    contamination=0.0017,
    random_state=42
)
# This builds trees that isolate anomalies.Fraud transactions get isolated quickly.
model.fit(X_train)

# Predictions
pred = model.predict(X_test)

# Convert predictions
pred = [1 if x == -1 else 0 for x in pred]

# Evaluation
print(classification_report(y_test, pred))

# Save model
joblib.dump(model, "models/isolation_forest.pkl")

print("Model saved successfully")