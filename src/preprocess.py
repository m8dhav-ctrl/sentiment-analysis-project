import re

def clean_text(text):
    """
    Simple text cleaning:
    - Remove non-letters
    - Convert to lowercase
    """
    # Remove everything except letters
    text = re.sub('[^a-zA-Z]', ' ', str(text))
    
    # Convert to lowercase
    text = text.lower()
    
    return text