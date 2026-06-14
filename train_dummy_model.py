from src.bias_classifier import BiasClassifier
from src.topic_model import TopicModel
import pandas as pd
import os

def train_dummy():
    print("Training dummy models for demonstration...")
    
    # Dummy Data (Synthetic to ensure classes exist)
    data = [
        ("The government's new tax policy is a disaster for the working class and favors the wealthy elite.", "Left"),
        ("Socialist policies are destroying the economy and stifling innovation.", "Right"),
        ("The president signed the bill into law yesterday after a long debate.", "Center"),
        ("Corporations need to be held accountable for their greed and environmental destruction.", "Left"),
        ("We need strictly enforced borders and stronger military spending to ensure safety.", "Right"),
        ("The study shows a correlation between income inequality and crime rates.", "Center"),
        ("Universal healthcare is a fundamental human right.", "Left"),
        ("Tax cuts for job creators will trickle down and benefit everyone.", "Right"),
        ("The weather forecast predicts rain for the upcoming weekend.", "Center"),
        ("Unions are essential for protecting workers' rights against corporate tyranny.", "Left"),
        ("Free market capitalism is the best way to allocate resources.", "Right"),
        ("The committee met to discuss the budget allocation for the next fiscal year.", "Center")
    ]
    
    df = pd.DataFrame(data, columns=['text', 'label'])
    
    # Train Bias Classifier
    clf = BiasClassifier()
    clf.train(df['text'], df['label'])
    clf.save('data/models')
    print("Bias Classifier trained and saved.")
    
    # Train Topic Model (using just the text)
    tm = TopicModel(n_topics=3)
    tm.fit(df['text'])
    tm.save('data/models')
    print("Topic Model trained and saved.")
    
    print("Done! You can now run the app.")

if __name__ == "__main__":
    train_dummy()
