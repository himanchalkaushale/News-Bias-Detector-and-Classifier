import shap
import numpy as np

def explain_prediction(pipeline, text):
    """
    Generates SHAP values for the prediction to explain political bias.
    Args:
        pipeline: The trained sklearn pipeline (tfidf + classifier)
        text: The preprocessed text string
    Returns:
        dict: {'top_words': list of (word, score)}
    """
    # SHAP Linear Explainer works best with the model and the masker (vectorizer)
    # But since we have a pipeline, we need to extract steps.
    try:
        model = pipeline.named_steps['clf']
        vectorizer = pipeline.named_steps['tfidf']
        
        # We need a masker for text. 
        # For efficiency, we can just use the coefficients directly if it's a linear model.
        # SHAP on linear models: shap_values = X * coef
        
        feature_names = vectorizer.get_feature_names_out()
        tfidf_matrix = vectorizer.transform([text])
        
        # Get the predicted class index
        probs = pipeline.predict_proba([text])[0]
        pred_idx = np.argmax(probs)
        
        # Get coefficients for the predicted class
        if model.classes_.shape[0] > 2:
            # Multi-class
            coefs = model.coef_[pred_idx]
        else:
            # Binary (coef_ is 1D for class 1, -coef_ for class 0)
            coefs = model.coef_[0] if pred_idx == 1 else -model.coef_[0]
            
        # Calculate contribution: feature_value * coefficient
        # tfidf_matrix is sparse, map to feature names
        feature_index = tfidf_matrix.indices
        feature_values = tfidf_matrix.data
        
        contributions = []
        for i, val in zip(feature_index, feature_values):
            word = feature_names[i]
            score = val * coefs[i]
            contributions.append((word, score))
            
        # Sort by absolute score descending
        contributions.sort(key=lambda x: abs(x[1]), reverse=True)
        
        return contributions[:20]  # Top 20 contributing features
    except Exception as e:
        print(f"Explainability error: {e}")
        return []

def get_highlighted_text(raw_text, bias_words, emotion_words):
    """
    Generates structured HTML with sparse, meaningful highlights on original text.
    
    Principles:
    1. Only highlight raw_text (preserve punctuation/case).
    2. Strict filtering: Words > 4 chars, high importance only.
    3. EXCLUDE GENERIC INSTITUTIONAL WORDS (Stoplist).
    4. EXCLUDE NAMED ENTITIES (NER filter for emotion words).
    5. Limit total highlights to ~15 to avoid noise.
    6. Use regex word boundaries (\b) to avoid partial matches.
    """
    import re
    
    # --- 0. Stoplist & Configuration ---
    # Words that should NEVER be highlighted, even if they appear in SHAP or Emotion lexicons.
    # These are neutral authority/institutional terms often flagged incorrectly.
    INSTITUTIONAL_STOPLIST = {
        'court', 'judge', 'government', 'commission', 'ministry', 'department',
        'authority', 'official', 'state', 'federal', 'national', 'policy',
        'order', 'law', 'legal', 'act', 'bill', 'president', 'minister',
        'senate', 'congress', 'parliament', 'committee', 'report', 'statement',
        'announced', 'said', 'told', 'according', 'public', 'agency', 'council'
    }
    
    STOPWORDS = {'this', 'that', 'with', 'from', 'have', 'articles', 'news', 'said', 'says', 'would', 'could', 'should'}
    
    # --- 0b. Named Entity Recognition (NER) Filter ---
    # Extract named entities using spaCy to avoid highlighting proper nouns as emotional words
    # This prevents highlighting names of people, organizations, locations, etc.
    try:
        import spacy
        nlp = spacy.load("en_core_web_sm")
        doc = nlp(raw_text)
        named_entities = set([ent.text.lower() for ent in doc.ents])
    except Exception as e:
        # If spaCy fails, continue without NER filtering
        print(f"NER extraction failed: {e}")
        named_entities = set()
    
    # --- 1. Filter Bias Words (Blue) ---
    # bias_words is list of (word, score) from SHAP
    # Filter: > 3 chars, skip stopwords, skip institutional words
    filtered_bias = []
    
    for word, score in bias_words:
        w_lower = word.lower()
        if (len(w_lower) > 3 
            and w_lower not in STOPWORDS 
            and w_lower not in INSTITUTIONAL_STOPLIST):
            filtered_bias.append((w_lower, score))
            
    # Take top 10 absolute importance
    filtered_bias.sort(key=lambda x: abs(x[1]), reverse=True)
    top_bias = filtered_bias[:10]
    
    bias_map = {w: s for w, s in top_bias}
    
    # --- 2. Filter Emotion Words (Red) ---
    # emotion_words is list of words to highlight red
    # Limit to top 5-8 unique words, strictly NOT in stoplist or named entities
    unique_emotions = []
    seen_emotions = set()
    
    for w in emotion_words:
        w_lower = w.lower()
        if (len(w_lower) > 3 
            and w_lower not in seen_emotions 
            and w_lower not in STOPWORDS 
            and w_lower not in INSTITUTIONAL_STOPLIST
            and w_lower not in named_entities):  # NEW: Skip named entities
            unique_emotions.append(w_lower)
            seen_emotions.add(w_lower)
            
    top_emotions = unique_emotions[:8]
    emotion_set = set(top_emotions)
    
    # --- 3. Regex Replacement Strategy ---
    
    # Combine all targets
    all_targets = set(bias_map.keys()) | emotion_set
    if not all_targets:
        return raw_text
        
    # Escape words for regex
    escaped_targets = [re.escape(w) for w in all_targets]
    # Sort by length descending to match longest phrases first
    escaped_targets.sort(key=len, reverse=True)
    
    # Regex pattern: \b(word1|word2|...)\b, case insensitive
    pattern = re.compile(r'\b(' + '|'.join(escaped_targets) + r')\b', re.IGNORECASE)
    
    highlights_count = 0
    max_highlights = 20 # Slightly higher cap, but we rely on input filtering mostly
    
    def replace_match(match):
        nonlocal highlights_count
        if highlights_count >= max_highlights:
            return match.group(0) # Stop highlighting
            
        original_word = match.group(0)
        lower_word = original_word.lower()
        
        # Double check stoplist and NER (redundant but safe)
        if lower_word in INSTITUTIONAL_STOPLIST or lower_word in named_entities:
             return original_word
        
        # Determine style
        style = ""
        title = ""
        
        # Bias check (Blue)
        if lower_word in bias_map:
            score = bias_map[lower_word]
            # Intensity based on score abs value
            # Standardize opacity between 0.2 and 0.6 (lighter for readability)
            opacity = min(max(abs(score) * 10, 0.2), 0.6) 
            style = f"background-color: rgba(0, 100, 255, {opacity}); color: black; padding: 0 2px; border-radius: 3px;"
            title = f"Political Framing: {score:.3f}"
            highlights_count += 1
            return f'<span style="{style}" title="{title}">{original_word}</span>'
            
        # Emotion check (Red)
        elif lower_word in emotion_set:
            style = "background-color: rgba(255, 50, 50, 0.2); color: black; padding: 0 2px; border-radius: 3px;"
            title = "Emotional Language"
            highlights_count += 1
            return f'<span style="{style}" title="{title}">{original_word}</span>'
            
        return original_word

    # Apply replacement
    highlighted_text = pattern.sub(replace_match, raw_text)
    
    # Convert newlines to HTML breaks for display
    highlighted_text = highlighted_text.replace('\n', '<br><br>')
    
    return highlighted_text

