# tests/test_basic.py
from src.basic import BasicTokenizer
from src.regex import RegexTokenizer

def test_basic_tokenizer_flow(sample_text):
    """
    Tests the BasicTokenizer training, encoding, and decoding cycle.
    """
    tokenizer = BasicTokenizer()
    
    # Train with a small vocab size (256 bytes + 10 merges)
    tokenizer.train(sample_text, vocab_size=266, verbose=False)
    
    encoded = tokenizer.encode(sample_text)
    decoded = tokenizer.decode(encoded)
    
    # Assert that the decoded text matches the original input exactly
    assert decoded == sample_text
    # Assert that compression actually happened (tokens < raw bytes)
    assert len(encoded) < len(sample_text.encode('utf-8'))

def test_regex_tokenizer_flow(training_corpus):
    """
    Tests the RegexTokenizer which handles splitting by pattern before merging.
    """
    tokenizer = RegexTokenizer()
    tokenizer.train(training_corpus, vocab_size=300, verbose=False)
    
    # Test encoding a string that wasn't exactly in the training set
    test_str = "Unicode representation"
    ids = tokenizer.encode(test_str)
    decoded = tokenizer.decode(ids)
    
    assert decoded == test_str