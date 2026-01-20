# demo.py
import time
from src.gpt4 import GPT4Tokenizer

def main():
    print("⏳ Loading GPT-4 Tokenizer model...")
    start = time.time()
    
    # Initialize the tokenizer
    tokenizer = GPT4Tokenizer()
    
    print(f"✅ Model loaded in {time.time() - start:.2f} seconds.\n")

    # 1. Test Arabic & English Mixed
    text = "Hello World! 🌍 مرحبا بكم في الذكاء الاصطناعي"
    print(f"🔹 Input: '{text}'")
    
    ids = tokenizer.encode(text)
    print(f"🔢 Token IDs: {ids}")
    print(f"📊 Token Count: {len(ids)}")
    
    decoded = tokenizer.decode(ids)
    print(f"🔁 Decoded: '{decoded}'")
    
    assert text == decoded
    print("\n------------------------------------------------\n")

    # 2. Test Special Tokens (Chat Format)
    chat_text = "<|endoftext|>User: ازي الحال؟<|endofprompt|>Assistant: الحمد لله!"
    print(f"🔹 Chat Input: '{chat_text}'")
    
    ids = tokenizer.encode(chat_text)
    print(f"🔢 Chat IDs: {ids}")
    
    # Check if special token ID (100257) exists
    if 100257 in ids:
        print("✅ Special Token <|endoftext|> detected correctly!")
        
    decoded_chat = tokenizer.decode(ids)
    print(f"🔁 Decoded Chat: '{decoded_chat}'")

if __name__ == "__main__":
    main()