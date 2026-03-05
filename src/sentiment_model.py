import pandas as pd
import pickle
import json
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def main():
    # Define file paths based on Partnr requirements
    raw_data_path = "data/Tweets.csv"
    preprocessed_data_path = "output/preprocessed_data.csv"
    
    # Output file paths
    vectorizer_out = "output/tfidf_vectorizer.pkl"
    model_out = "output/sentiment_model.pkl"
    metrics_out = "output/sentiment_metrics.json"
    predictions_out = "output/sentiment_predictions.csv"

    print("Loading data for sentiment modeling...")
    # Load the preprocessed text 
    try:
        clean_df = pd.read_csv(preprocessed_data_path)
    except FileNotFoundError:
        print(f"Error: Could not find {preprocessed_data_path}. Preprocessing must run first.")
        return

    # Load the raw data to get the target labels ('airline_sentiment')
    try:
        raw_df = pd.read_csv(raw_data_path)
    except FileNotFoundError:
        print(f"Error: Could not find raw data at {raw_data_path}.")
        return

    # Merge to align cleaned text with target labels using tweet_id
    df = pd.merge(clean_df, raw_df[['tweet_id', 'airline_sentiment']], on='tweet_id', how='inner')
    
    # Drop rows where cleaned_text might be NaN after preprocessing
    df = df.dropna(subset=['cleaned_text', 'airline_sentiment'])

    X = df['cleaned_text']
    y = df['airline_sentiment']

    print("Splitting data into train and test sets...")
    X_train, X_test, y_train, y_test, id_train, id_test = train_test_split(
        X, y, df['tweet_id'], test_size=0.2, random_state=42
    )

    print("Fitting TF-IDF Vectorizer...")
    vectorizer = TfidfVectorizer(max_features=5000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # Save the vectorizer 
    os.makedirs("output", exist_ok=True)
    with open(vectorizer_out, 'wb') as f:
        pickle.dump(vectorizer, f)
    print(f"Saved vectorizer to {vectorizer_out}")

    print("Training Logistic Regression model...")
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_vec, y_train)

    # Save the model 
    with open(model_out, 'wb') as f:
        pickle.dump(model, f)
    print(f"Saved model to {model_out}")

    print("Generating predictions and calculating metrics...")
    y_pred = model.predict(X_test_vec)

    # Calculate required metrics [cite: 233, 238, 239, 240, 241]
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision_macro": float(precision_score(y_test, y_pred, average='macro', zero_division=0)),
        "recall_macro": float(recall_score(y_test, y_pred, average='macro', zero_division=0)),
        "f1_score_macro": float(f1_score(y_test, y_pred, average='macro', zero_division=0))
    }

    # Save metrics to JSON 
    with open(metrics_out, 'w') as f:
        json.dump(metrics, f, indent=4)
    print(f"Saved metrics to {metrics_out}")

    # Save predictions to CSV 
    # Required columns: tweet_id, predicted_sentiment [cite: 250, 251]
    predictions_df = pd.DataFrame({
        'tweet_id': id_test,
        'predicted_sentiment': y_pred
    })
    predictions_df.to_csv(predictions_out, index=False)
    print(f"Saved predictions to {predictions_out}")
    print("Sentiment modeling complete!")

if __name__ == "__main__":
    main()