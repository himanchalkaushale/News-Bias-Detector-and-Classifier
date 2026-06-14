from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
try:
    from nrclex import NRCLex
except ImportError:
    NRCLex = None

def analyze_sentiment(text):
    """
    Analyzes the sentiment of the text.
    Returns:
        dict: {
            'vader_score': float (compound score), 
            'vader_label': str (Positive/Negative/Neutral),
            'emotions': dict (emotion frequencies)
        }
    """
    if not text:
        return {
            'vader_score': 0.0,
            'vader_label': 'Neutral',
            'emotions': {}
        }
        
    # VADER Analysis
    analyzer = SentimentIntensityAnalyzer()
    vader_scores = analyzer.polarity_scores(text)
    compound = vader_scores['compound']
    
    if compound >= 0.05:
        label = 'Positive'
    elif compound <= -0.05:
        label = 'Negative'
    else:
        label = 'Neutral'
        
    # NRC Emotion Analysis
    emotions = {}
    emotional_words = [] # List of words that triggered emotions
    
    if NRCLex:
        try:
            emotion_obj = NRCLex(text)
            # NRCLex return raw counts or frequencies. We use frequencies (affect_frequencies).
            # It returns a dict like {'fear': 0.1, 'anger': 0.05...}
            emotions = emotion_obj.affect_frequencies
            
            # Extract words contributing to specific emotions
            # emotion_obj.affect_dict is {word: [emotions]}
            # We only want words corresponding to high intensity emotions, not just 'positive'/'negative'
            target_emotions = {'anger', 'fear', 'joy', 'sadness', 'disgust', 'surprise'}
            
            for word, emotion_list in emotion_obj.affect_dict.items():
                if any(e in target_emotions for e in emotion_list):
                    emotional_words.append(word)
                    
        except Exception:
            emotions = {'error': 'Failed to run NRCLex'}
    else:
        emotions = {'error': 'NRCLex not installed'}
        
    return {
        'vader_score': compound,
        'vader_label': label,
        'emotions': emotions,
        'emotional_words': emotional_words
    }

