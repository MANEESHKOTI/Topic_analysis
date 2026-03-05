import pandas as pd
import pickle
import json
import os
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
import pyLDAvis
import pyLDAvis.lda_model  # <-- Updated import

def main():
    # File paths
    preprocessed_data_path = "output/preprocessed_data.csv"
    lda_model_out = "output/lda_model.pkl"
    topics_out = "output/topics.json"
    vis_out = "output/lda_visualization.html"

    print("Loading data for topic modeling...")
    try:
        df = pd.read_csv(preprocessed_data_path)
        # Drop any rows that became entirely empty after preprocessing
        df = df.dropna(subset=['cleaned_text'])
    except FileNotFoundError:
        print(f"Error: Could not find {preprocessed_data_path}. Run preprocess.py first.")
        return

    text_data = df['cleaned_text']

    print("Vectorizing text for LDA...")
    tf_vectorizer = CountVectorizer(max_df=0.95, min_df=2, max_features=1000)
    tf = tf_vectorizer.fit_transform(text_data)

    print("Training LDA model (this might take a moment)...")
    n_components = 5 
    lda_model = LatentDirichletAllocation(n_components=n_components, random_state=42)
    lda_model.fit(tf)

    # 1. Save the LDA model (.pkl)
    os.makedirs("output", exist_ok=True)
    with open(lda_model_out, 'wb') as f:
        pickle.dump(lda_model, f)
    print(f"Saved LDA model to {lda_model_out}")

    # 2. Extract top words and save to JSON
    print("Extracting top words for each topic...")
    tf_feature_names = tf_vectorizer.get_feature_names_out()
    n_top_words = 10
    topics_dict = {}

    for topic_idx, topic in enumerate(lda_model.components_):
        top_features_ind = topic.argsort()[:-n_top_words - 1:-1]
        top_features = [tf_feature_names[i] for i in top_features_ind]
        topics_dict[f"topic_{topic_idx}"] = top_features

    with open(topics_out, 'w') as f:
        json.dump(topics_dict, f, indent=4)
    print(f"Saved topics dictionary to {topics_out}")

    # 3. Generate pyLDAvis visualization
    print("Generating pyLDAvis HTML visualization...")
    # Generate the visualization data using the updated helper
    vis_data = pyLDAvis.lda_model.prepare(lda_model, tf, tf_vectorizer) # <-- Updated method call
    pyLDAvis.save_html(vis_data, vis_out)
    print(f"Saved interactive visualization to {vis_out}")

    print("Topic modeling complete!")

if __name__ == "__main__":
    main()