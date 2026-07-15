# NLP_shakespearon
NLP Activities Using Shakespeare Dataset
NLP Lab Activities (1–7) Using Shakespeare Dataset
Overview

This project demonstrates the application of Natural Language Processing (NLP) techniques across seven different real-world domains using a single base dataset: the Shakespearean and Modern English Conversational Dataset.

The dataset was transformed into multiple domain-specific datasets to simulate tasks such as social media moderation, legal document analysis, emotion detection, bias detection, essay scoring, mental health monitoring, and climate misinformation detection.

Each lab explores different NLP pipelines including text preprocessing, embeddings, transformer models, topic modeling, classification, regression, and summarization.

Dataset

Base Dataset:
Shakespearean and Modern English Conversational Dataset

Columns:

id – unique identifier

translated_dialog – modern English text

og_response – original Shakespearean line

stringlengths – text length

The dataset was mapped into seven synthetic datasets, each tailored to a specific NLP task.

Lab Activities
Activity 1 – Social Media Ethics Detection

Goal: Detect hate speech, misinformation, and ethical violations.

Techniques Used

Byte Pair Encoding (BPE)

Topic Modeling (LDA)

XLM-RoBERTa Transformer

Key Outcome
The model achieved high accuracy but struggled with minority classes due to dataset imbalance.

Activity 2 – Legal Document Summarization & Precedent Retrieval

Goal: Automatically retrieve similar legal cases and generate summaries.

Techniques Used

TF-IDF Vectorization

Latent Semantic Analysis (LSA)

Nearest Neighbor Retrieval

Extractive Summarization

Abstractive Summarization (T5)

Key Outcome
The system successfully retrieved relevant legal precedents and produced concise summaries.

Activity 3 – Personality & Emotion Detection

Goal: Identify emotions from text and analyze personality signals.

Techniques Used

SBERT sentence embeddings

Word2Vec embeddings

Logistic Regression classification

GPT-based emotional text expansion

Key Outcome
SBERT significantly outperformed Word2Vec due to better semantic representation.

Activity 4 – Bias Detection in Job Descriptions

Goal: Detect gender, racial, and age bias in job postings.

Techniques Used

ALBERT Transformer classifier

Topic Modeling (LDA)

GPT-based bias rewriting

Key Outcome
The model achieved 97% accuracy, successfully detecting biased language patterns.

Activity 5 – Automated Essay Scoring

Goal: Predict essay scores and generate improvement feedback.

Techniques Used

TF-IDF (1-gram & 2-gram)

Ridge Regression

Rule-based feedback generation

Performance

Validation R² ≈ 0.70

Test R² ≈ 0.69

Key Outcome
The system produced reasonable essay scores and generated useful feedback suggestions.

Activity 6 – Mental Health Detection

Goal: Identify depression and stress signals from text.

Techniques Used

BERT embeddings

Logistic Regression classifier

Macro-F1 evaluation for imbalance

Key Outcome
The model detected neutral text accurately but struggled with minority distress categories due to class imbalance.

Activity 7 – Climate Misinformation Detection & Policy Summarization

Goal: Detect climate misinformation and summarize environmental policy text.

Techniques Used

TF-IDF + Logistic Regression classifier

T5 transformer summarizer

Key Outcome
The classifier struggled with misinformation detection due to limited positive samples, while T5 generated readable summaries.

Visualizations Included

The project includes several analytical visualizations:

Confusion matrices for classification tasks

Emotion distribution bar chart

Topic-word LDA charts

Essay score scatter plots

Predicted score distribution graphs

Climate misinformation confusion matrix

T5 summarization pipeline diagram

These visualizations help explain model behavior and dataset imbalance.

Technologies Used

Python

PyTorch

HuggingFace Transformers

Scikit-learn

NLTK

SentenceTransformers

Gensim

Matplotlib / Seaborn

Key Learnings

Transformer models provide superior contextual understanding compared to traditional embeddings.

Dataset imbalance significantly affects classification performance.

Classical ML models remain effective for many NLP tasks when combined with proper feature engineering.

NLP systems can be applied across multiple domains including law, education, mental health, and climate communication.

Real-World Applications

Social media moderation systems

AI-assisted legal research tools

Personality and sentiment analysis

Fair hiring and HR analytics

Automated essay grading platforms

Mental health monitoring systems

Climate misinformation detection

Related Sustainable Development Goals (SDGs)

This project aligns with several UN SDGs:

SDG 3: Good Health and Well-being

SDG 4: Quality Education

SDG 5: Gender Equality

SDG 10: Reduced Inequalities

SDG 13: Climate Action

SDG 16: Peace, Justice and Strong Institutions

Author

Vardhan Shandilya

Project developed as part of NLP Laboratory Activities demonstrating the application of modern natural language processing techniques across diverse domains.
