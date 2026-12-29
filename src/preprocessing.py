import re
import html
import nltk
from nltk.tokenize import word_tokenize
from nltk import pos_tag
from nltk.corpus import wordnet
from nltk.stem import PorterStemmer, WordNetLemmatizer

# Initialize NLP tools
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

def clean_text(text):

    # Decode HTML entities
    text = html.unescape(str(text))

    # Convert to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", "", text)

    # Remove user mentions
    text = re.sub(r"@\w+", "", text)

    # Remove RT markers
    text = re.sub(r"\brt\b", "", text)

    # Preserve hashtag words
    text = re.sub(r"#(\w+)", r"\1", text)

    # Expand common contractions
    text = re.sub(r"n't\b", " not", text)
    text = re.sub(r"'re\b", " are", text)
    text = re.sub(r"'ve\b", " have", text)
    text = re.sub(r"'ll\b", " will", text)
    text = re.sub(r"'m\b", " am", text)
    text = re.sub(r"'d\b", " would", text)
    text = re.sub(r"'s\b", " is", text)

    # Keep letters and numbers
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text
def get_wordnet_pos(tag):

    if tag.startswith("J"):
        return wordnet.ADJ
    elif tag.startswith("V"):
        return wordnet.VERB
    elif tag.startswith("N"):
        return wordnet.NOUN
    elif tag.startswith("R"):
        return wordnet.ADV

    return wordnet.NOUN
def preprocess_text(text):

    # Step 1: Clean text
    cleaned_text = clean_text(text)

    # Step 2: Tokenization
    tokens = word_tokenize(cleaned_text)

    # Step 3: Preserve all tokens for contextual information
    # No stopword removal in the initial baseline

    # Step 4: Stemming
    stemmed_tokens = [
        stemmer.stem(word) for word in tokens
    ]

    # Step 5: Lemmatization
    tagged_words = pos_tag(tokens)

    lemmatized_tokens = [
        lemmatizer.lemmatize(word, get_wordnet_pos(tag))
        for word, tag in tagged_words
    ]

    return {
        "cleaned": cleaned_text,
        "tokens": tokens,
        "stemmed": stemmed_tokens,
        "lemmatized": lemmatized_tokens
    }


if __name__ == "__main__":

    sample = "You are NOT welcome here! Visit https://example.com #BadBehavior"

    result = preprocess_text(sample)

    print("\n========== IMPROVED NLP PIPELINE ==========")

    for key, value in result.items():
        print(f"\n{key.upper()}:")
        print(value)