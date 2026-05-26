import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib

# Load dataset
data = pd.read_csv("dataset.csv")

# Input data
X = data[["Experience"]]

# Output data
y = data["Salary"]

# Create model
model = LinearRegression()

# Train model
model.fit(X, y)

# Save trained model
joblib.dump(model, "salary_model.pkl")

print("Model trained successfully!")
