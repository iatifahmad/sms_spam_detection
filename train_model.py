from sklearn.model_selection import  GridSearchCV
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
import load_dataset
import joblib
import  train_model


# Build the pipeline by combining vectorization and classification
pipeline = Pipeline([
                    ("vectorizer", load_dataset.vectorizer),
                    ("classifier", MultinomialNB())
                    ])

# Define the parameter grid for hyperparameter tuning
param_grid = {
"classifier__alpha": [0.01, 0.1, 0.15, 0.2, 0.25, 0.5, 0.75, 1.0]
            }
# Perform the grid search with 5-fold cross-validation and the F1-score as metric
grid_search = GridSearchCV(pipeline,param_grid,cv=5,scoring="f1")

# Fit the grid search on the full dataset
grid_search.fit(load_dataset.df["message"], load_dataset.y)

# Extract the best model identified by the grid search
best_model = grid_search.best_estimator_
print("Best model parameters:", grid_search.best_params_)

# Save the trained model to a file for future use
model_filename = 'spam_detection_model.joblib'
joblib.dump(train_model.best_model, model_filename)
print(f"Model saved to {model_filename}")

# ========================== preprocessing for new messages and prediction with the trained model can also be done after saving the model like in save_model.py and model_test.py============================

#Example SMS messages for evaluation
# new_messages = [
#                 "Congratulations! You have won a free iPhone. Click the link to claim your prize now!",
#                 "You have been selected for a cash reward of $5000! Reply WIN to claim instantly.",
#                 "Hey, are we still meeting up for lunch today?",
#                 "FREE entry in a weekly competition to win an iPad. Just text WIN to 80085 now!",
#                 "Urgent! Your account has been compromised. Verify your details here: www.fakebank.com/verify",
#                 "Reminder: Your appointment is scheduled for tomorrow at 10am.",
#                 "Hey Atif, are we still meeting at the cafe after class today?",
#                 "URGENT! Your bank account has been suspended. Verify immediately at secure-login-update.com",
#                 "Don't forget to bring your laptop for tomorrow's group presentation.",
#                 "Congratulations! You've won a $1000 Walmart gift card. Go to http://bit.ly/1234 to claim now.",
#                 "Can you send me the report by the end of the day? Thanks!",
#                 "Can you send me the cybersecurity notes when you get time?",
#                 "FREE entry into our weekly draw for a brand new car. Text LUCKY to 90090 now!",
#                 "Your package has been delivered successfully. Thank you for shopping with us.",
#                 "Exclusive offer! Get cheap loans approved in minutes with zero documentation.",
#                 "I'll call you tonight after football practice.",

  
#                 ]

# import re
# from nltk.tokenize import word_tokenize
# from nltk.corpus import stopwords
# from nltk.stem import PorterStemmer
# def preprocess_message(message):
#     stop_words = set(stopwords.words("english"))
#     stemmer = PorterStemmer()
#     message = message.lower()
#     message = re.sub(r"[^a-z\s$!]", "", message)
#     tokens = word_tokenize(message)
#     tokens = [word for word in tokens if word not in stop_words]
#     tokens = [stemmer.stem(word) for word in tokens]
#     return " ".join(tokens)
# # Preprocess and vectorize messages
# processed_messages = [preprocess_message(msg) for msg in new_messages]
# # Transform preprocessed messages into feature vectors
# X_new = best_model.named_steps["vectorizer"].transform(processed_messages)
# # Predict with the trained classifier
# predictions = best_model.named_steps["classifier"].predict(X_new)
# prediction_probabilities = best_model.named_steps["classifier"].predict_proba(X_new)

# Display predictions and probabilities for each evaluated message
# for i, msg in enumerate(new_messages):
#     prediction = "Spam" if predictions[i] == 1 else "Not-Spam"
#     spam_probability = prediction_probabilities[i][1]  # Probability of being spam
#     ham_probability = prediction_probabilities[i][0]   
#     # Probability of being not spam
#     print(f"Message: {msg}")
#     print(f"Prediction: {prediction}")
#     print(f"Spam Probability: {spam_probability:.2f}")
#     print(f"Not-Spam Probability: {ham_probability:.2f}")
#     print("-" * 50)