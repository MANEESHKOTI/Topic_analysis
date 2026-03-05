import streamlit as st
import pandas as pd
import json
import plotly.express as px
import streamlit.components.v1 as components

# Set page config
st.set_page_config(page_title="NLP Analysis Dashboard", layout="wide")

def load_data():
    try:
        # Load raw dataset for overview
        df = pd.read_csv("data/Tweets.csv")
        return df
    except FileNotFoundError:
        return None

def main():
    st.title("Social Media Sentiment & Topic Analysis Dashboard")
    st.markdown("This dashboard presents the results of the NLP pipeline on the Twitter US Airline Sentiment dataset.")

    # 1. Overview of the dataset [cite: 113]
    st.header("1. Dataset Overview")
    df = load_data()
    if df is not None:
        st.write(f"Total number of tweets: {len(df)}")
        st.dataframe(df[['tweet_id', 'airline_sentiment', 'text']].head(10))
        
        # 2. Distribution of sentiment [cite: 114]
        st.subheader("Sentiment Distribution")
        sentiment_counts = df['airline_sentiment'].value_counts().reset_index()
        sentiment_counts.columns = ['Sentiment', 'Count']
        fig = px.pie(sentiment_counts, values='Count', names='Sentiment', 
                     title='Overall Sentiment Distribution',
                     color_discrete_sequence=px.colors.qualitative.Pastel)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.error("Raw dataset not found in data/Tweets.csv. Please ensure the data is loaded.")

    st.divider()

    # Model Metrics Section [cite: 298]
    st.header("2. Sentiment Model Performance")
    try:
        with open("output/sentiment_metrics.json", "r") as f:
            metrics = json.load(f)
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Accuracy", f"{metrics.get('accuracy', 0):.4f}")
        col2.metric("Macro Precision", f"{metrics.get('precision_macro', 0):.4f}")
        col3.metric("Macro Recall", f"{metrics.get('recall_macro', 0):.4f}")
        col4.metric("Macro F1-Score", f"{metrics.get('f1_score_macro', 0):.4f}")
    except FileNotFoundError:
        st.warning("Sentiment metrics not found. Please run the sentiment pipeline first.")

    st.divider()

    # Topic Modeling Section [cite: 115, 299]
    st.header("3. Topic Modeling Results")
    
    st.subheader("Top Words per Topic")
    try:
        with open("output/topics.json", "r") as f:
            topics = json.load(f)
        
        # Display topics in a clean grid
        cols = st.columns(len(topics))
        for idx, (topic_name, words) in enumerate(topics.items()):
            with cols[idx % len(cols)]:
                st.markdown(f"**{topic_name.replace('_', ' ').title()}**")
                st.write(", ".join(words))
    except FileNotFoundError:
        st.warning("Topics JSON not found. Please run the topic modeling pipeline first.")

    st.subheader("Interactive Topic Visualization")
    # Embed the HTML visualization [cite: 116]
    try:
        with open("output/lda_visualization.html", "r", encoding="utf-8") as f:
            html_string = f.read()
        components.html(html_string, width=1300, height=800, scrolling=True)
    except FileNotFoundError:
        st.warning("LDA visualization HTML not found. Please run the topic modeling pipeline first.")

if __name__ == "__main__":
    main()