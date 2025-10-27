"""
Machine Learning Module for WhatsApp Chat Analysis
Contains functions for text preprocessing and LDA topic modeling
"""

import streamlit as st
import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
import warnings

warnings.filterwarnings('ignore')


@st.cache_resource
def download_nltk_resources():
    """
    Download required NLTK resources.
    Uses st.cache_resource to download only once per session.
    """
    resources = [
        ('corpora/stopwords', 'stopwords'),
        ('tokenizers/punkt', 'punkt'),
        ('corpora/wordnet', 'wordnet'),
        ('corpora/omw-1.4', 'omw-1.4')  # Required for WordNet lemmatizer
    ]
    
    for path, name in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            try:
                nltk.download(name, quiet=True)
            except Exception as e:
                st.warning(f"Could not download {name}: {e}")
    
    return True


def preprocess_text(messages):
    """
    Preprocess chat messages for topic modeling.
    
    Parameters:
        messages (pd.Series): Series of text messages from the chat
    
    Returns:
        list: List of processed text tokens (list of lists)
    
    Steps:
        1. Remove URLs and non-alphabetic characters
        2. Convert to lowercase
        3. Tokenize
        4. Remove stopwords
        5. Lemmatize words
    """
    # Ensure NLTK resources are downloaded
    download_nltk_resources()
    
    # Initialize lemmatizer and stopwords
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))
    
    # Additional custom stopwords for WhatsApp chats
    custom_stopwords = {
        'message', 'deleted', 'omitted', 'media', 'image', 'video', 'audio',
        'sticker', 'gif', 'document', 'contact', 'location', 'missed', 'voice',
        'call', 'https', 'http', 'www', 'com'
    }
    stop_words.update(custom_stopwords)
    
    processed_texts = []
    
    for message in messages:
        # Skip if message is None or not a string
        if pd.isna(message) or not isinstance(message, str):
            continue
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', message, flags=re.MULTILINE)
        
        # Remove non-alphabetic characters (but keep spaces)
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Convert to lowercase
        text = text.lower()
        
        # Simple tokenization - split by whitespace as fallback
        try:
            tokens = word_tokenize(text)
        except Exception:
            # Fallback to simple split if word_tokenize fails
            tokens = text.split()
        
        # Remove stopwords and lemmatize
        processed_tokens = []
        for token in tokens:
            if token not in stop_words and len(token) > 2:
                try:
                    lemmatized = lemmatizer.lemmatize(token)
                    processed_tokens.append(lemmatized)
                except Exception:
                    # If lemmatization fails, use the original token
                    processed_tokens.append(token)
        
        # Only add if there are meaningful tokens
        if processed_tokens:
            processed_texts.append(processed_tokens)
    
    return processed_texts


def perform_lda_topic_modeling(processed_texts, num_topics=5, passes=15, random_state=42):
    """
    Perform LDA topic modeling on preprocessed text using scikit-learn.
    
    Parameters:
        processed_texts (list): List of processed text tokens from preprocess_text()
        num_topics (int): Number of topics to discover (default: 5)
        passes (int): Max iterations for LDA (default: 15)
        random_state (int): Random seed for reproducibility (default: 42)
    
    Returns:
        tuple: (topics_dict, lda_model, vectorizer, doc_topic_matrix)
            - topics_dict: Dictionary mapping topic numbers to word distributions
            - lda_model: Trained LDA model object
            - vectorizer: CountVectorizer used to create document-term matrix
            - doc_topic_matrix: Document-topic probability matrix
    """
    # Check if we have enough data
    if len(processed_texts) < num_topics:
        raise ValueError(f"Not enough documents ({len(processed_texts)}) for {num_topics} topics. "
                        f"Please reduce the number of topics or ensure you have more messages.")
    
    # Convert processed tokens back to strings for sklearn
    processed_docs = [" ".join(tokens) for tokens in processed_texts]
    
    # Create document-term matrix using CountVectorizer
    vectorizer = CountVectorizer(
        max_df=0.7,  # Ignore terms that appear in > 70% of documents
        min_df=2,    # Ignore terms that appear in < 2 documents
        max_features=1000,  # Limit to top 1000 features
        stop_words='english'
    )
    
    try:
        doc_term_matrix = vectorizer.fit_transform(processed_docs)
    except ValueError as e:
        raise ValueError(f"Error creating document-term matrix: {str(e)}. "
                        "Try using more messages or reducing the number of topics.")
    
    # Check if matrix is valid
    if doc_term_matrix.shape[1] == 0:
        raise ValueError("No valid terms found after preprocessing. "
                        "Try using different text or fewer topics.")
    
    # Train LDA model
    lda_model = LatentDirichletAllocation(
        n_components=num_topics,
        random_state=random_state,
        max_iter=passes * 10,  # Convert passes to max_iter
        learning_method='online',
        batch_size=128,
        n_jobs=-1  # Use all CPU cores
    )
    
    # Fit the model and get document-topic matrix
    doc_topic_matrix = lda_model.fit_transform(doc_term_matrix)
    
    # Extract topics in a readable format
    topics_dict = {}
    feature_names = vectorizer.get_feature_names_out()
    
    for topic_idx, topic in enumerate(lda_model.components_):
        # Get top words for this topic
        top_indices = topic.argsort()[-10:][::-1]  # Top 10 words
        top_words = [(feature_names[i], topic[i] / topic.sum()) 
                     for i in top_indices]
        topics_dict[f"Topic {topic_idx + 1}"] = top_words
    
    return topics_dict, lda_model, vectorizer, doc_topic_matrix


def get_topic_distribution(lda_model, doc_topic_matrix):
    """
    Get the distribution of topics across all documents.
    
    Parameters:
        lda_model: Trained LDA model
        doc_topic_matrix: Document-topic probability matrix from LDA
    
    Returns:
        pd.DataFrame: DataFrame with topic distribution statistics
    """
    # Create DataFrame from document-topic matrix
    df = pd.DataFrame(doc_topic_matrix)
    
    # Calculate statistics
    stats = pd.DataFrame({
        'Average Probability': df.mean(),
        'Max Probability': df.max(),
        'Documents Count': (df > 0.1).sum()  # Count docs where topic has >10% probability
    })
    
    stats.index = [f'Topic {i+1}' for i in stats.index]
    
    return stats


def format_topics_for_display(topics_dict):
    """
    Format topics dictionary for clean display in Streamlit.
    
    Parameters:
        topics_dict (dict): Dictionary of topics from perform_lda_topic_modeling()
    
    Returns:
        str: Formatted string ready for display
    """
    formatted_output = ""
    
    for topic_name, words in topics_dict.items():
        formatted_output += f"**{topic_name}:**\n"
        
        # Sort by probability (descending) and format
        top_words = ", ".join([f"{word} ({prob:.3f})" for word, prob in words])
        formatted_output += f"{top_words}\n\n"
    
    return formatted_output


def get_top_words_per_topic(topics_dict, top_n=5):
    """
    Extract just the top N words from each topic (without probabilities).
    
    Parameters:
        topics_dict (dict): Dictionary of topics
        top_n (int): Number of top words to extract per topic
    
    Returns:
        dict: Dictionary mapping topic names to list of top words
    """
    top_words = {}
    
    for topic_name, words in topics_dict.items():
        top_words[topic_name] = [word for word, prob in words[:top_n]]
    
    return top_words
