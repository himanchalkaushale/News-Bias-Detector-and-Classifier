import newspaper
from newspaper import Article, Config
import datetime

def scrape_article(url):
    """
    Scrapes the article content from the given URL.
    Returns:
        dict: {'title': str, 'text': str, 'authors': list, 'publish_date': str, 'success': bool, 'error': str}
    """
    user_agent = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
    config = Config()
    config.browser_user_agent = user_agent
    config.request_timeout = 10

    try:
        article = Article(url, config=config)
        article.download()
        article.parse()
        
        # NLP call for better segmentation (keyword extraction, summary) if needed later
        # It also helps populate some metadata fields
        try:
            article.nlp()
        except:
            pass # NLP features are optional, don't fail if nltk data missing
        
        # Basic validation
        text = article.text
        if not text or len(text) < 100:
             return {
                'title': '',
                'text': '',
                'authors': [],
                'publish_date': None,
                'success': False,
                'error': 'Article text is too short or empty. May be paywalled or failed to parse.'
            }

        return {
            'title': article.title,
            'text': text, # Return original raw text with punctuation
            'authors': article.authors,
            'publish_date': str(article.publish_date) if article.publish_date else None,
            'success': True,
            'error': None
        }
    except Exception as e:
        return {
            'title': '',
            'text': '',
            'authors': [],
            'publish_date': None,
            'success': False,
            'error': f'Failed to scrape article: {str(e)}'
        }

