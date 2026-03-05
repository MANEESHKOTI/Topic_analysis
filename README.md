# Social Media Sentiment and Topic Analysis Platform

## Overview
This project is a containerized Natural Language Processing (NLP) pipeline designed to analyze sentiment and model topics from the Twitter US Airline Sentiment dataset. It includes robust text preprocessing, feature extraction using TF-IDF, sentiment classification, topic modeling via LDA, and an interactive Streamlit dashboard to visualize the insights from 14,640 tweets.

## Setup Instructions
The entire application is containerized using Docker to ensure reproducibility. 

1. **Data Placement:** Place the raw dataset (`Tweets.csv`) inside the `data/` directory.
2. **Build the Environment:**
   ```bash
   docker-compose build
Run the Pipeline Sequentially: Execute the following scripts to generate the required models and metrics in the output/ directory:

Bash
docker-compose run --rm app python src/preprocess.py
docker-compose run --rm app python src/sentiment_model.py
docker-compose run --rm app python src/topic_model.py
Launch the Dashboard:

Bash
docker-compose up -d
Navigate to http://localhost:8501 in your web browser.

Model Selection & Tuning
Sentiment Analysis: A Logistic Regression model paired with a TF-IDF vectorizer was chosen as the baseline. This combination is highly interpretable, fast to train, and serves as an industry-standard baseline for text classification tasks, preventing data leakage through scikit-learn pipelines.

Topic Modeling: Latent Dirichlet Allocation (LDA) was implemented using a CountVectorizer (which generally performs better for LDA than TF-IDF). We initialized the model with n_components=5.

Summary of Findings
Sentiment Model Performance:
The baseline Logistic Regression model performed remarkably well on the classification task, yielding the following metrics:

Accuracy: 79.47%

Macro Precision: 76.76%

Macro Recall: 67.78%

Macro F1-Score: 71.15%

Discovered Topics:
The LDA model successfully clustered the corpus into 5 distinct, highly interpretable topics that reflect common airline customer experiences:

Topic 0 (Cancellations/Booking): flight, cancel, get, book, tomorrow, seat, ticket

Topic 1 (Positive Feedback): thank, good, service, great, customer, like, love

Topic 2 (Delays/Waiting): flight, delay, hour, plane, gate, wait, bag, late

Topic 3 (General Complaints): bad, fly, airline, customer, service, pay, time

Topic 4 (Customer Support): call, help, please, phone, hold, service, customer

Users can explore the semantic distance between these topics via the interactive pyLDAvis chart embedded directly in the Streamlit dashboard.