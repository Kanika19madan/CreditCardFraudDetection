import pandas as pd
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import classification_report

print("Loading dataset...")

df = pd.read_csv("data/creditcard.csv")

X = df.drop("Class", axis=1)
y = df["Class"]

print("Training LOF model...")

lof = LocalOutlierFactor(
    n_neighbors=20,
    contamination=0.0017
)

pred = lof.fit_predict(X)

# Convert predictions
pred = [1 if x == -1 else 0 for x in pred]

print("Model evaluation:")
print(classification_report(y, pred))

print("LOF training complete.")


