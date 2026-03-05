import pandas as pd
import re
import spacy
import nltk
from nltk.corpus import stopwords
import os

# Ensure stopwords are available
nltk.download('stopwords', quiet=True)

# Load spaCy's small English model for lemmatization
# (We will make sure this is installed when we write the Dockerfile later)
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    print("Downloading spaCy model 'en_core_web_sm'...")
    spacy.cli.download("en_core_web_sm")
    nlp = spacy.load("en_core_web_sm")

stop_words = set(stopwords.words('english'))

def clean_text(text):
    if not isinstance(text, str):
        return ""
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Remove mentions (@user) and hashtags symbol (keeping the word)
    text = re.sub(r'\@\w+', '', text)
    text = text.replace('#', '')
    
    # Remove punctuation (keep only alphanumeric and spaces)
    text = re.sub(r'[^\w\s]', '', text)
    
    # Tokenization, Stopword Removal, and Lemmatization via spaCy
    doc = nlp(text)
    cleaned_tokens = [
        token.lemma_ for token in doc 
        if token.text not in stop_words and not token.is_space
    ]
    
    return " ".join(cleaned_tokens)

def main():
    # File paths based on required directory structure
    input_path = "data/Tweets.csv"  # Assuming standard name for the downloaded Kaggle dataset
    output_path = "output/preprocessed_data.csv"
    
    print(f"Loading raw data from {input_path}...")
    try:
        df = pd.read_csv(input_path)
    except FileNotFoundError:
        print(f"Error: Could not find dataset at {input_path}. Make sure it's placed in the data/ directory.")
        return

    print("Cleaning text data... this might take a minute.")
    # The requirement specifically asks for 'cleaned_text'
    df['cleaned_text'] = df['text'].apply(clean_text)
    
    # Filter down to the required columns: tweet_id and cleaned_text
    final_df = df[['tweet_id', 'cleaned_text']]
    
    # Ensure output directory exists
    os.makedirs("output", exist_ok=True)
    
    print(f"Saving preprocessed data to {output_path}...")
    final_df.to_csv(output_path, index=False)
    print("Preprocessing complete!")

if __name__ == "__main__":
    main()