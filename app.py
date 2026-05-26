from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# Load trained model
model = joblib.load("salary_model.pkl")

# Home page
@app.route('/')
def home():
    return render_template('index.html')

# Prediction page
@app.route('/predict', methods=['POST'])
def predict():

    # Get experience from form
    experience = float(request.form['experience'])

    # Predict salary
    prediction = model.predict([[experience]])

    # Round result
    salary = round(prediction[0], 2)

    # Send result to HTML page
    return render_template('result.html', salary=salary)

# Run Flask app
if __name__ == '__main__':
    app.run(debug=True)
