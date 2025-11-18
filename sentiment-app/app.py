from flask import Flask, render_template, request
from sentiment import analyze_sentiment
import os

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    user_text = request.form['text']
    sentiment, confidence = analyze_sentiment(user_text)
    return render_template('index.html', text=user_text, sentiment=sentiment, confidence=confidence)

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)
