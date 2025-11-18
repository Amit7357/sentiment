import pickle
import os

# Load model files from the model folder
model_path = os.path.join(os.path.dirname(__file__), 'model')

with open(os.path.join(model_path, 'vectorizer.pkl'), 'rb') as f:
    vectorizer = pickle.load(f)

with open(os.path.join(model_path, 'classifier.pkl'), 'rb') as f:
    classifier = pickle.load(f)

# Function to analyze sentiment
def analyze_sentiment(text):
    vectorized_text = vectorizer.transform([text])
    sentiment = classifier.predict(vectorized_text)[0]
    probabilities = classifier.predict_proba(vectorized_text)[0]
    
    # Get confidence score
    sentiment_index = list(classifier.classes_).index(sentiment)
    confidence = round(probabilities[sentiment_index] * 100, 2)
    
    return sentiment, confidence
