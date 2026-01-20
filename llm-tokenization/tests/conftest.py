# tests/conftest.py
import pytest

@pytest.fixture
def sample_text():
    """
    Returns a short sample text containing English, Emoji, and Arabic.
    Useful for quick cycle checks.
    """
    return "Hello World! This is a test. 🦄 مرحبا بالعالم"

@pytest.fixture
def training_corpus():
    """
    Returns a larger text corpus mixed with English definitions and Arabic text.
    Used for training the tokenizer in tests.
    """
    return """
    Unicode is a computing industry standard for the consistent, encoding, representation, 
    and handling of text expressed in most of the world's writing systems.
    الذكاء الاصطناعي هو سلوك وخصائص معينة تتسم بها البرامج الحاسوبية، 
    تجعله يحاكي القدرات الذهنية البشرية وأنماط عملها.
    """