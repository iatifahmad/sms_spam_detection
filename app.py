from flask import Flask, request, jsonify, render_template
import joblib
import re
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Initialize Flask app
app = Flask(__name__)

# Load the trained model
model_filename = 'spam_detection_model.joblib'
try:
    model = joblib.load(model_filename)
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")

def preprocess_message(message):
    """Mirrors the exact preprocessing used during model training/testing."""
    stop_words = set(stopwords.words("english"))
    stemmer = PorterStemmer()
    message = message.lower()
    message = re.sub(r"[^a-z\s$!]", "", message)
    tokens = word_tokenize(message)
    tokens = [word for word in tokens if word not in stop_words]
    tokens = [stemmer.stem(word) for word in tokens]
    return " ".join(tokens)

@app.route('/')
def home():
    """Serves the main web page."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """API endpoint to receive text and return the spam prediction."""
    try:
        data = request.get_json()
        raw_message = data.get('message', '')

        if not raw_message:
            return jsonify({'error': 'No message provided'}), 400

        # Preprocess and predict
        processed_message = preprocess_message(raw_message)
        prediction_val = model.predict([processed_message])[0]
        probabilities = model.predict_proba([processed_message])[0]

        # Format results
        result = "Spam" if prediction_val == 1 else "Not Spam"
        ham_prob = round(probabilities[0] * 100, 2)
        spam_prob = round(probabilities[1] * 100, 2)

        return jsonify({
            'prediction': result,
            'spam_probability': spam_prob,
            'ham_probability': ham_prob
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Run the server on port 5000
    app.run(debug=True, port=5000)