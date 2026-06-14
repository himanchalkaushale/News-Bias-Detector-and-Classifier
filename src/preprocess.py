import re
import spacy
import string

# Global fallback if spacy model is missing
try:
    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
except OSError:
    try:
        from spacy.cli import download
        download("en_core_web_sm")
        nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
    except:
        # Fallback to simple tokenizer if model download fails (e.g. permission issues)
        nlp = None

def remove_leakage(text):
    """
    Removes patterns that might lead to data leakage:
    - URLs
    - Email addresses
    - "By [Author]" patterns
    - Publisher handles (e.g. @CNN)
    """
    # Remove URLs
    text = re.sub(r'http\S+|www\.\S+', '', text)
    # Remove emails
    text = re.sub(r'\S+@\S+', '', text)
    # Remove twitter handles
    text = re.sub(r'@\S+', '', text)
    # Remove "By [Name]" patterns common in news
    text = re.sub(r'(?i)^By\s+[\w\s]+', '', text) # Start of line
    text = re.sub(r'(?i)\nBy\s+[\w\s]+', '\n', text) # Newline
    
    return text

def clean_text(text):
    """
    Preprocesses text:
    - Leakage removal
    - Lowercasing
    - Removing punctuation
    - Lemmatization (using spaCy)
    - Stopword removal
    """
    if not text:
        return ""
        
    # 1. Leakage Prevention
    text = remove_leakage(text)
    
    # 2. Lowercase and strip
    text = text.lower().strip()
    
    if nlp:
        # spaCy processing
        doc = nlp(text)
        tokens = [token.lemma_ for token in doc if not token.is_stop and not token.is_punct and not token.like_num]
        return " ".join(tokens)
    else:
        # Fallback processing if spaCy fails
        # Simple stopword list
        stopwords = {"the", "a", "an", "in", "on", "at", "to", "for", "of", "and", "or", "is", "are", "was", "were", "be", "this", "that"}
        tokens = text.split()
        tokens = [t.strip(string.punctuation) for t in tokens]
        tokens = [t for t in tokens if t and t not in stopwords and not t.isdigit()]
        return " ".join(tokens)

