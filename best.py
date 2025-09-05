import streamlit as st
import pandas as pd
import numpy as np
import re
import string
import joblib
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from gensim.models import Word2Vec
from transformers import BertTokenizer, BertModel
import torch
import tweepy
from datetime import datetime, timedelta, timezone

# Set up Twitter API
bearer_token = "AAAAAAAAAAAAAAAAAAAAAO9puQEAAAAAibBDDQEa%2BOYP%2BI%2BkQNdGzbfgOQQ%3DSryMUwRRPymuUcj0pA44K7TkHdRKXPE8LQrBeXkrQsIKgUHWDd"
client = tweepy.Client(bearer_token=bearer_token)

# Load NLTK resources
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('wordnet')
nltk.download('omw-1.4')

# Function to clean and tokenize text
def clean_and_tokenize(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'@\w+|#', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\d+', '', text)
    
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word not in stop_words]
    
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    
    return tokens

# Load the trained models and vectorizers
best_rf = joblib.load('random_forest_model_with_bert.joblib')
word2vec_model = Word2Vec.load("word2vec_beast.model")
tfidf_vectorizer = joblib.load('tfidf_vectorizer_beast.joblib')

# Custom CSS to add a background image, change title color, and add text-stroke
page_bg_img = '''
<style> 
[data-testid="stAppViewContainer"] {
    background-image: url("https://static.vecteezy.com/system/resources/previews/022/874/470/non_2x/wildfire-forest-burning-4k-digital-painting-illustration-of-trees-that-burn-wild-flames-raging-trough-the-environment-background-wallpaper-red-flames-generate-ai-free-photo.jpg");
    background-size: cover;
    background-attachment: fixed;
    background-repeat: no-repeat;
    background-position: center;
}

h1 {
    color: white;
    -webkit-text-stroke: 1px black;
}
.red-text {
    color: white;
    font-size: 1.8em;
    -webkit-text-stroke: 1px black;
}
.tweet-container {
    background: rgba(0, 0, 0, 0.7);
    padding: 10px;
    border-radius: 10px;
    color: white;
}
.result-container-green {
    background: rgba(0, 128, 0, 0.7); /* Green background */
    padding: 10px;
    border-radius: 10px;
    color: white;
}
.result-container-red {
    background: rgba(255, 0, 0, 0.7); /* Red background */
    padding: 10px;
    border-radius: 10px;
    color: white;
}
</style>
'''
st.markdown(page_bg_img, unsafe_allow_html=True)

# Load the BERT model
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
bert_model = BertModel.from_pretrained('bert-base-uncased')

# Function to get BERT embeddings
def get_bert_embeddings(text, tokenizer, model):
    inputs = tokenizer(text, return_tensors='pt', padding=True, truncation=True, max_length=128)
    outputs = model(**inputs)
    cls_embeddings = outputs.last_hidden_state[:, 0, :].detach().numpy()
    return cls_embeddings

# Function to get average Word2Vec vector
def get_average_word2vec(tokens, model, vector_size):
    valid_tokens = [token for token in tokens if token in model.wv]
    if not valid_tokens:
        return np.zeros(vector_size)
    return np.mean([model.wv[token] for token in valid_tokens], axis=0)

# Function to fetch tweet text from URL
def fetch_tweet_text(url):
    tweet_id = url.split('/')[-1]
    tweet = client.get_tweet(tweet_id, tweet_fields=['text'])
    return tweet.data['text']

# Helper function to fetch user details
def fetch_user_details(user_id):
    try:
        user = client.get_user(id=user_id, user_fields=['name', 'location'])
        if user and user.data:
            return user.data.get('name', "Unknown"), user.data.get('location', "Unknown")
        else:
            st.error("Failed to fetch user details. No data returned.")
            return "Unknown", "Unknown"
    except tweepy.TooManyRequests as e:
        st.error("Rate limit exceeded. Please try again later.")
        return "Unknown", "Unknown"
    except tweepy.Forbidden as e:
        st.error("Access to the user's data is forbidden. They might have a protected account.")
        return "Unknown", "Unknown"
    except Exception as e:
        st.error(f"An error occurred when fetching user details: {e}")
        return "Unknown", "Unknown"

# Function to fetch recent disaster-related tweets
def fetch_recent_disaster_tweets(time_frame):
    query = "flood OR earthquake OR hurricane OR wildfire OR tornado OR storm OR tsunami OR cyclone OR mudslide OR hailstorm OR thunderstorm OR typhoon"
    end_time = datetime.now(timezone.utc) - timedelta(seconds=10)  # Ensure end_time is at least 10 seconds before now
    
    if time_frame == 'Last 5 hours':
        start_time = end_time - timedelta(hours=5)
    else:  # 'Today'
        start_time = datetime.combine(datetime.utcnow().date(), datetime.min.time()).replace(tzinfo=timezone.utc)

    try:
        tweets = client.search_recent_tweets(
            query=query,
            start_time=start_time.isoformat(),
            end_time=end_time.isoformat(),
            max_results=10,  # Fetch 10 tweets to then filter to 5
            tweet_fields=['text', 'author_id', 'created_at']
        )
        
        recent_tweets = []
        for tweet in tweets.data[:5]:  # Limit to the first 5 tweets
            user_name, user_location = fetch_user_details(tweet.author_id)
            recent_tweets.append({
                "text": tweet.text,
                "user_id": tweet.author_id,
                "user_name": user_name,
                "user_location": user_location,
                "created_at": tweet.created_at
            })

        return recent_tweets

    except tweepy.TooManyRequests as e:
        st.error("Rate limit exceeded. Please try again later.")
        return []
    except Exception as e:
        st.error(f"An error occurred: {e}")
        return []

# Streamlit app
st.title('Disaster Tweet Classifier')
st.markdown('<p class="red-text">Enter a tweet URL or tweet text to predict if it is about a real disaster.</p>', unsafe_allow_html=True)

# Input text box for tweet URL or tweet text
input_type = st.radio("Input type", ("URL", "Text"))
user_input = st.text_area("Enter Tweet URL or Text")

# Prediction button
if st.button("Predict"):
    if user_input:
        if input_type == "URL":
            tweet_text = fetch_tweet_text(user_input)
        else:
            tweet_text = user_input

        cleaned_text = clean_and_tokenize(tweet_text)
        
        # Get features for prediction
        tfidf_features = tfidf_vectorizer.transform([' '.join(cleaned_text)])
        word2vec_features = np.array([get_average_word2vec(cleaned_text, word2vec_model, 300)])
        bert_features = get_bert_embeddings(' '.join(cleaned_text), tokenizer, bert_model)
        
        combined_features = np.hstack([tfidf_features.toarray(), word2vec_features, bert_features])
        
        # Predict using the trained model
        prediction = best_rf.predict(combined_features)
        prediction_proba = best_rf.predict_proba(combined_features)

        # Display the tweet along with the prediction result
        result_class = 'result-container-green' if prediction_proba[0][1] >= 0.5 else 'result-container-red'
        result_text = 'This tweet is likely about a real disaster' if prediction_proba[0][1] >= 0.5 else 'This tweet is not likely about a real disaster'
        
        st.markdown(f'''
        <div class="tweet-container">
            <p>Tweet: {tweet_text}</p>
            <div class="{result_class}">{result_text}</div>
        </div>
        ''', unsafe_allow_html=True)

# Select time frame for recent tweets
time_frame = st.radio("Select time frame for recent tweets", ("Last 5 hours", "Today"))

# Button to fetch recent disaster tweets
if st.button("Fetch Recent Disaster Tweets"):
    recent_tweets = fetch_recent_disaster_tweets(time_frame)
    if recent_tweets:
        for tweet in recent_tweets:
            st.markdown(f'''
            <div class="tweet-container">
                <p><strong>User ID:</strong> {tweet['user_id']} <strong>Name:</strong> {tweet['user_name']} <strong>Location:</strong> {tweet['user_location']} <strong>Created At:</strong> {tweet['created_at']}</p>
                <p><strong>Tweet:</strong> {tweet['text']}</p>
            </div>
            ''', unsafe_allow_html=True)
    else:
        st.write("No recent disaster tweets found.")
