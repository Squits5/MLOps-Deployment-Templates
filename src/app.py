from flask import Flask, request, jsonify
import joblib

app = Flask(__name__)
model = joblib.load('model.pkl') # Assume a pre-trained model

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json(force=True)
    prediction = model.predict([data['features']])
    return jsonify(prediction.tolist())

if __name__ == '__main__':
    # Dummy model for demonstration
    class DummyModel:
        def predict(self, features):
            return [sum(f) for f in features]
    joblib.dump(DummyModel(), 'model.pkl')
    app.run(debug=True)
