# LLM Tokenization Lab 🧠

A professional, modular implementation of Byte Pair Encoding (BPE) for Large Language Models. This project demonstrates how modern tokenizers work, from basic BPE to a fully compatible **GPT-4 tokenizer**.

## 🚀 Features

- **Basic Tokenizer**: Pure BPE implementation for educational purposes.
- **Regex Tokenizer**: Advanced splitting using GPT-4 regex patterns to prevent merging across categories (e.g., punctuation, numbers).
- **GPT-4 Compatibility**: A tokenizer that perfectly matches OpenAI's `cl100k_base` (tiktoken), including:
  - Exact token ID matching.
  - Byte shuffling logic.
  - Handling of **Special Tokens** (e.g., `<|endoftext|>`, `<|fim_prefix|>`).
- **Professional Structure**: Clean separation of source code (`src`), utilities (`utils`), and tests (`tests`).
- **Robust Testing**: Comprehensive test suite using `pytest`.

## 📂 Project Structure

```text
llm-tokenization/
├── data/                   # Raw training data
├── notebooks/              # Jupyter notebooks for experiments
├── src/                    # Core source code
│   ├── base.py             # Abstract base class for tokenizers
│   ├── basic.py            # Simple BPE implementation
│   ├── regex.py            # Regex-based splitting (GPT-2/4 style)
│   └── gpt4.py             # GPT-4 specific logic (Recovering merges, special tokens)
├── tests/                  # Test suite
│   ├── conftest.py         # Shared test fixtures (Arabic/English data)
│   ├── test_basic.py       # Tests for Basic & Regex tokenizers
│   └── test_gpt4.py        # Validation against OpenAI's tiktoken
├── utils/                  # Helper functions (get_stats, merge)
├── demo.py                 # Live demonstration script
├── pyproject.toml          # Project configuration & dependencies
└── README.md               # Project documentation

```

## 🛠️ Installation

Ensure you have Python 3.12+ installed.

### Using `uv` (Recommended)

This project is managed with modern tooling.

```bash
# install dependencies
uv sync

```

## 💻 Usage

### 1. Using the GPT-4 Tokenizer

This tokenizer mimics OpenAI's `cl100k_base` perfectly.

```python
from src.gpt4 import GPT4Tokenizer

# Initialize
tokenizer = GPT4Tokenizer()

# Encode text (Supports Multilingual & Emoji)
text = "Hello World! 🦄 مرحبا بالذكاء الاصطناعي"
ids = tokenizer.encode(text)
print(f"Token IDs: {ids}")

# Decode back
decoded = tokenizer.decode(ids)
print(f"Decoded: {decoded}")

```

### 2. Handling Special Tokens

You can handle special tokens like `<|endoftext|>` easily.

```python
chat_text = "<|endoftext|>User: Hello<|endofprompt|>Assistant: Hi there!"

# The tokenizer automatically detects special tokens defined in the class
ids = tokenizer.encode(chat_text)
print(ids) 
# Output will include IDs for special tokens (e.g., 100257)

```

### 3. Training a Custom Tokenizer

If you want to train your own BPE model from scratch:

```python
from src.basic import BasicTokenizer

text = "Your training corpus goes here..."
tokenizer = BasicTokenizer()

# Train with a target vocabulary size (256 bytes + N merges)
tokenizer.train(text, vocab_size=500, verbose=True)

print(tokenizer.encode("test"))

```

## 🧪 Testing

This project uses `pytest` for rigorous testing. The test suite verifies:

* Cycle consistency (Encode -> Decode = Original).
* Exact match with OpenAI's `tiktoken`.
* Handling of Arabic, Emojis, and Code.

Run the tests:

```bash
pytest -v
```

## 📚 References & Inspiration

* **Andrej Karpathy's minbpe**: The core logic is inspired by the `minbpe` lecture.
* **OpenAI Tiktoken**: Used as the ground truth for GPT-4 tokenization verification.
* **SentencePiece**: Concepts of byte-fallback and unigram models (future scope).

---
