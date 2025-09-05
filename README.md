
# Disaster Tweet Classifier

This project focuses on classifying tweets to determine if they are related to real disasters or not. It uses natural language processing (NLP) techniques and machine learning models for classification.

## Overview
Twitter is a widely used platform where users often share real-time information about events such as natural disasters. This project aims to automatically classify whether a tweet is about a real disaster or not. The classification is based on the textual content of the tweets using machine learning techniques.
## Dataset
The dataset used in this project (tweets1.csv) contains tweets labeled with binary target values:

-> 0: Not indicating real disasters

-> 1: Indicating real disasters

### Exploratory Data Analysis
The dataset consists of:

-> Total tweets: 11,370

-> Tweets not indicating real disasters: 9,256

-> Tweets indicating real disasters: 2,114

## Preprocessing
The tweets undergo several preprocessing steps:

Text cleaning: Lowercasing, removing URLs, usernames, and punctuation
Tokenization: Splitting text into tokens (words)
Stopword removal: Filtering out common English stopwords
Lemmatization: Reducing words to their base or root form
## Feature Engineering
Two types of features are extracted from the cleaned text:

TF-IDF Features: Using TfidfVectorizer to convert text data into TF-IDF vectors.
Word2Vec Features: Training a Word2Vec model on the tokenized text to obtain word embeddings and averaging them to get tweet-level embeddings.
## Model Training
The Random Forest classifier is trained using RandomizedSearchCV for hyperparameter tuning:

Random Forest parameters tuned:

n_estimators

max_depth

min_samples_split

min_samples_leaf

bootstrap
## Evaluation
The model performance on the test set:

Accuracy: 88.26%
Classification Report: Precision, recall, and F1-score for both classes (disaster and non-disaster tweets).
## Files Included
tweets1.csv: Dataset containing labeled tweets.
tfidf_vectorizer_best.joblib: Saved TF-IDF vectorizer.
word2vec_best.model: Saved Word2Vec model.
best_random_forest_model.joblib: Saved best Random Forest classifier model.
## Setup Instructions
To run the project locally:
Install the required libraries:

pip install pandas numpy scikit-learn nltk gensim

Download NLTK resources:

import nltk
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('wordnet')
nltk.download('omw-1.4')

Clone the repository:

git clone <repository-url>
cd <repository-directory>

Execute the main script or run the Streamlit app:

streamlit run <streamlit_app_name.py>


## Usage
Input a tweet to the Streamlit app interface and click "Predict" to classify it.
Upload a CSV file with tweet data to get batch predictions.
## License
This project is licensed under the MIT License - see the LICENSE file for details.
