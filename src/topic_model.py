from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib
import os
import numpy as np

class TopicModel:
    def __init__(self, n_topics=5):
        self.n_topics = n_topics
        self.vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        self.model = NMF(n_components=n_topics, random_state=42)
        self.fitted = False

    def fit(self, texts):
        """
        Fits the NMF model on a list of texts.
        """
        if len(texts) == 0:
            return
        tfidf = self.vectorizer.fit_transform(texts)
        self.model.fit(tfidf)
        self.fitted = True

    def get_topics(self, n_top_words=10):
        """
        Returns a dictionary of topics and their top words.
        """
        if not self.fitted:
            return {}
        
        feature_names = self.vectorizer.get_feature_names_out()
        topics = {}
        for topic_idx, topic in enumerate(self.model.components_):
            top_words = [feature_names[i] for i in topic.argsort()[:-n_top_words - 1:-1]]
            topics[f"Topic {topic_idx+1}"] = top_words
        return topics

    def extract_topics(self, text):
        """
        Extracts dominant topics for a single text.
        Returns:
            dict: {'dominant_topic': str, 'topic_distribution': dict, 'keywords': list}
        """
        if not self.fitted:
            return {'dominant_topic': 'Model not trained', 'topic_distribution': {}, 'keywords': []}
        
        tfidf = self.vectorizer.transform([text])
        topic_dist = self.model.transform(tfidf)[0]
        
        # Normalize to sum to 1 (NMF outputs are non-negative but not strictly probabilities, but we can normalize)
        if topic_dist.sum() > 0:
            topic_dist = topic_dist / topic_dist.sum()
        
        dominant_topic_idx = np.argmax(topic_dist)
        dominant_topic = f"Topic {dominant_topic_idx+1}"
        
        # Get keywords for the dominant topic
        topics_map = self.get_topics()
        keywords = topics_map.get(dominant_topic, [])
        
        # Format distribution
        dist_dict = {f"Topic {i+1}": float(score) for i, score in enumerate(topic_dist)}
        
        return {
            'dominant_topic': dominant_topic,
            'topic_distribution': dist_dict,
            'keywords': keywords
        }

    def save(self, path):
        if not os.path.exists(path):
            os.makedirs(path)
        joblib.dump(self.model, os.path.join(path, 'nmf_model.pkl'))
        joblib.dump(self.vectorizer, os.path.join(path, 'tfidf_topic.pkl'))

    def load(self, path):
        model_path = os.path.join(path, 'nmf_model.pkl')
        vec_path = os.path.join(path, 'tfidf_topic.pkl')
        if os.path.exists(model_path) and os.path.exists(vec_path):
            self.model = joblib.load(model_path)
            self.vectorizer = joblib.load(vec_path)
            self.fitted = True
            return True
        return False

