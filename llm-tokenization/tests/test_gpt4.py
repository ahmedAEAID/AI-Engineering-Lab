# tests/test_gpt4.py
import pytest
import tiktoken
from src.gpt4 import GPT4Tokenizer

# Using parametrization to test multiple cases including Arabic and Code
@pytest.mark.parametrize("text_input", [
    "Hello world",
    "Programming is fun <|endoftext|>",
    "مرحبا بكم في عالم الذكاء الاصطناعي",  # Arabic Case
    "🦄 🐍 🤖",                          # Emoji Case
    "def code(): return True",             # Code Case
    "   Space   Test   "                   # Whitespace Case
])
def test_gpt4_compatibility(text_input):
    """
    Verifies that our GPT4Tokenizer produces identical token IDs 
    to OpenAI's official tiktoken library.
    """
    # 1. Our Implementation
    my_tokenizer = GPT4Tokenizer()
    # Note: Our encode handles special tokens automatically if configured
    my_ids = my_tokenizer.encode(text_input)
    my_decoded = my_tokenizer.decode(my_ids)
    
    # 2. Official Implementation
    enc = tiktoken.get_encoding("cl100k_base")
    # allowed_special="all" allows tiktoken to process special tokens like <|endoftext|>
    openai_ids = enc.encode(text_input, allowed_special="all")
    
    # Assertions
    assert my_ids == openai_ids, f"Mismatch found for input: {text_input}"
    assert my_decoded == text_input, "Decoding failed to reconstruct original text"

def test_special_tokens_custom():
    """
    Tests initialization with custom special tokens.
    """
    special_tokens = {
        '<|custom_token|>': 100258
    }
    tokenizer = GPT4Tokenizer(special_tokens=special_tokens)
    
    text = "Hello <|custom_token|> World"
    ids = tokenizer.encode(text)
    
    # Check if the custom token ID (100258) is present in the output list
    assert 100258 in ids
    
    decoded = tokenizer.decode(ids)
    assert decoded == text