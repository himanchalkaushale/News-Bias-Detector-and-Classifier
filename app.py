import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from src import scraper, preprocess, sentiment, bias_classifier, topic_model, explainability

# Setup Page
st.set_page_config(page_title="News Bias Detector", layout="wide")

# Load Models (Cached)
@st.cache_resource
def load_models():
    # Bias Classifier
    bc = bias_classifier.BiasClassifier()
    if not bc.load('data/models'):
        # Just initialize empty if no model found
        pass
        
    # Topic Model
    tm = topic_model.TopicModel()
    if not tm.load('data/models'):
        pass
        
    return bc, tm

bias_model, topic_model_inst = load_models()

def main():
    st.title("📰 News Bias Detection System")
    st.markdown("""
    **Analyze political bias, emotional tone, and topics in news articles.**
    *Note: This tool analyzes language patterns and framing, not factual accuracy.*
    """)
    
    # Sidebar
    st.sidebar.header("About")
    st.sidebar.info("This system uses NLP to detect political bias (Left/Center/Right), emotional tone, and dominant topics. It highlights words that contribute to the bias prediction.")
    
    # Input
    url = st.text_input("Enter News Article URL:", placeholder="https://example.com/article")
    analyze_btn = st.button("Analyze Article")
    
    if analyze_btn and url:
        if not url.startswith("http"):
            st.error("Please enter a valid URL (starting with http/https).")
            return
            
        with st.spinner("Scraping article..."):
            article_data = scraper.scrape_article(url)
            
        if not article_data['success']:
            st.error(article_data['error'])
            return
            
        # Display Article Info
        st.subheader(article_data['title'])
        st.caption(f"Authors: {', '.join(article_data['authors'])} | Published: {article_data['publish_date']}")
        
        # Preprocessing
        with st.spinner("Analyzing text..."):
            raw_text = article_data['text']
            clean_text = preprocess.clean_text(raw_text)
            
            # 1. Bias Prediction
            bias_result = bias_model.predict(clean_text)
            
            # 2. Sentiment Analysis
            sent_result = sentiment.analyze_sentiment(clean_text)
            
            # 3. Topic Modeling
            topic_result = topic_model_inst.extract_topics(clean_text)
            
            # 4. Explainability
            explanations = []
            if bias_model.fitted:
                explanations = explainability.explain_prediction(bias_model.pipeline, clean_text)
            
            # Highlight text generation
            # Explainability returns top contributing words from clean text
            # We map these back to raw text in get_highlighted_text
            
            # Wrapper for emotional words
            emotion_words_to_highlight = sent_result.get('emotional_words', [])

            # Update: explainability.get_highlighted_text takes raw_text
            highlighted_html = explainability.get_highlighted_text(article_data['text'], explanations, emotion_words_to_highlight)

        # --- Dashboard Layout ---
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.markdown("### 🔍 Knowledge Graph / Analysis")
            
            # Bias Score Layout
            st.markdown("#### Political Bias")
            if bias_result['label'] == 'Model not trained':
                st.warning("Bias Model not trained yet.")
            else:
                bias_label = bias_result['label']
                conf = bias_result['confidence']
                
                # Color code
                color = "grey"
                if bias_label == 'Left': color = "blue"
                elif bias_label == 'Right': color = "red"
                elif bias_label == 'Center': color = "purple"
                
                st.markdown(f"<h3 style='color: {color};'>{bias_label} ({conf:.1%})</h3>", unsafe_allow_html=True)
                
                # Progress bar for confidence
                st.progress(conf)
                
                # Explanation of bias labels
                with st.expander("ℹ️ What do Left, Center, and Right mean?"):
                    st.markdown("""
                    **These labels describe HOW an article is written, not whether it is true or correct.**
                    
                    **LEFT (Social-focused framing)**
                    - Language emphasizes public welfare, social responsibility, and collective impact
                    - Often discusses people, communities, environment, health, or inequality
                    
                    **CENTER (Neutral / informational framing)**
                    - Language focuses on factual reporting
                    - Uses neutral tone and institutional language
                    - Avoids strong emotional or ideological cues
                    
                    **RIGHT (Authority-focused framing)**
                    - Language emphasizes law, order, authority, and enforcement
                    - Uses directive or institutional wording such as "must", "strictly", or "enforce"
                    
                    ---
                    
                    **Important:**
                    - These labels describe language patterns, not political correctness
                    - An article can be factually correct in any category
                    - The system analyzes wording and framing, not intent or accuracy
                    """)
                
                # Full probs chart
                probs = bias_result['probs']
                if probs:
                    labels = list(probs.keys())
                    values = list(probs.values())
                    fig_bias, ax_bias = plt.subplots(figsize=(5, 1.5))
                    sns.barplot(x=values, y=labels, palette="coolwarm", ax=ax_bias)
                    ax_bias.set_xlim(0, 1)
                    st.pyplot(fig_bias)

            # Topic Modeling
            st.markdown("#### Dominant Topic")
            st.write(f"**{topic_result['dominant_topic']}**")
            if topic_result['keywords']:
                st.write(f"Keywords: {', '.join(topic_result['keywords'])}")
            
        with col2:
            st.markdown("#### Emotional Tone")
            st.metric("Overall Sentiment (VADER)", f"{sent_result['vader_label']} ({sent_result['vader_score']:.2f})")
            
            # Emotion Chart
            emotions = sent_result['emotions']
            if emotions and 'error' not in emotions:
                # Filter out 'positive' and 'negative' from NRC (keep specific emotions like anger, joy)
                specific_emotions = {k: v for k, v in emotions.items() if k not in ['positive', 'negative']}
                if specific_emotions:
                    fig_em, ax_em = plt.subplots(figsize=(4, 4))
                    ax_em.pie(specific_emotions.values(), labels=specific_emotions.keys(), autopct='%1.1f%%', startangle=90)
                    st.pyplot(fig_em)
            elif 'error' in emotions:
                st.warning(f"Emotion Analysis Error: {emotions['error']}")

        st.markdown("---")
        st.markdown("### 📝 Article Analysis & Explainability")
        
        # Legend
        st.markdown("""
        <div style="margin-bottom: 10px;">
            <span style="background-color: rgba(0, 100, 255, 0.4); padding: 2px 6px; border-radius: 4px; margin-right: 10px;">
                <b>Political Framing (Blue)</b>: Words influencing the bias prediction
            </span>
            <span style="background-color: rgba(255, 50, 50, 0.3); padding: 2px 6px; border-radius: 4px;">
                <b>Emotional Language (Red)</b>: Emotionally charged terms
            </span>
        </div>
        """, unsafe_allow_html=True)
        
        # Display highlighted text in a scrollable box
        st.markdown(f"""
        <div style="height: 400px; overflow-y: scroll; border: 1px solid #ccc; padding: 15px; border-radius: 5px; line-height: 1.6; font-family: sans-serif;">
            {highlighted_html}
        </div>
        """, unsafe_allow_html=True)
        
        # Raw Text Toggle
        with st.expander("View Scraped Keyword Analysis"):
             st.write(explanations)

if __name__ == "__main__":
    main()

