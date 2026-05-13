import joblib
import re
import joblib, re
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Load the trained model from the file
model_filename = 'spam_detection_model.joblib'

# Example SMS messages for evaluation
new_messages = ["Congratulations! You've won a $1000 Walmart gift card. Go to http://bit.ly/1234 to claim now.",
                "Hey, are we still meeting up for lunch today?",
                "Urgent! Your account has been compromised. Verify your details here: www.fakebank.com/verify",
                "You have been selected for a cash reward of $5000! Reply WIN to claim instantly.",
                "Reminder: Your appointment is scheduled for tomorrow at 10am.",
                "FREE entry in a weekly competition to win an iPad. Just text WIN to 80085 now!",
                "Can you send me the report by the end of the day? Thanks!",
                "URGENT! Your bank account has been suspended. Verify immediately at secure-login-update.com",
                "Congratulations! You have won a free iPhone. Click the link to claim your prize now!",
                "Hey Atif, are we still meeting at the cafe after class today?",
                "Don't forget to bring your laptop for tomorrow's group presentation.",
                "Can you send me the cybersecurity notes when you get time?",
                "FREE entry into our weekly draw for a brand new car. Text LUCKY to 90090 now!",
                "I'll call you tonight after football practice."
                "Your package has been delivered successfully. Thank you for shopping with us.",
                "Exclusive offer! Get cheap loans approved in minutes with zero documentation.",
                  
                ]

#Preprocess function that mirrors the training-time preprocessing
def preprocess_message(message):
    stop_words = set(stopwords.words("english"))
    stemmer = PorterStemmer()
    message = message.lower()
    message = re.sub(r"[^a-z\s$!]", "", message)
    tokens = word_tokenize(message)
    tokens = [word for word in tokens if word not in stop_words]
    tokens = [stemmer.stem(word) for word in tokens]
    return " ".join(tokens)

# Preprocess and vectorize messages
processed_messages = [preprocess_message(msg) for msg in new_messages]

loaded_model = joblib.load(model_filename)
predictions = loaded_model.predict(processed_messages)

# Display predictions and probabilities for each evaluated message
for i, msg in enumerate(processed_messages):
    prediction = "Spam" if predictions[i] == 1 else "Not-Spam"
      # Probability of being spam
    spam_probability = loaded_model.predict_proba([processed_messages[i]])[0][1]
       # Probability of being not spam
    ham_probability = loaded_model.predict_proba([processed_messages[i]])[0][0]
    print(f"Message: {new_messages[i]}")
    print(f"Prediction: {prediction}")
    print(f"Spam Probability: {spam_probability:.2f}")
    print(f"Not-Spam Probability: {ham_probability:.2f}")
    print("-" * 50)
