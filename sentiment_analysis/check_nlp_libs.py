try:
    import nltk
    print("nltk is available")
except ImportError:
    print("nltk is not available")

try:
    import spacy
    print("spacy is available")
except ImportError:
    print("spacy is not available")

try:
    import transformers
    print("transformers is available")
except ImportError:
    print("transformers is not available")
