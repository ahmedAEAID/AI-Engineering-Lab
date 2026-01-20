# src/base.py
import json

class Tokenizer:
    def __init__(self):
        # (int, int) -> int
        self.merges = {}
        # int -> bytes
        self.vocab = {}
        self.special_tokens = {}
        self.pattern = ""

    def train(self, text, vocab_size, verbose=False):
        raise NotImplementedError

    def encode(self, text):
        raise NotImplementedError

    def decode(self, ids):
        # Common decoding logic: join bytes and decode utf-8
        text_bytes = b"".join(self.vocab[idx] for idx in ids)
        text = text_bytes.decode("utf-8", errors="replace")
        return text

    def save(self, file_prefix):
        """
        Saves two files: .model (for loading) and .vocab (for human inspection)
        """
        model_file = file_prefix + ".model"
        # Write the model file (minimal data to reconstruct)
        with open(model_file, 'w', encoding="utf-8") as f:
            f.write("minbpe v1\n")
            f.write(f"{self.pattern}\n")
            f.write(f"{len(self.special_tokens)}\n")
            for special, idx in self.special_tokens.items():
                f.write(f"{special} {idx}\n")
            for idx1, idx2 in self.merges:
                f.write(f"{idx1} {idx2}\n")
        
        # Write a vocab file (just for inspection/debugging)
        vocab_file = file_prefix + ".vocab"
        with open(vocab_file, "w", encoding="utf-8") as f:
            for idx, token in self.vocab.items():
                s = render_token(token)
                f.write(f"[{idx}] {s}\n")

    def load(self, model_file):
        assert model_file.endswith(".model")
        merges = {}
        special_tokens = {}
        idx = 256
        
        with open(model_file, 'r', encoding="utf-8") as f:
            version = f.readline().strip()
            assert version == "minbpe v1"
            self.pattern = f.readline().strip()
            
            num_special = int(f.readline().strip())
            for _ in range(num_special):
                special, special_idx = f.readline().strip().split()
                special_tokens[special] = int(special_idx)
            
            for line in f:
                idx1, idx2 = map(int, line.split())
                merges[(idx1, idx2)] = idx
                idx += 1
        
        self.merges = merges
        self.special_tokens = special_tokens
        self.vocab = self._build_vocab()

    def _build_vocab(self):
        # Use the common helper or implement locally if imports are tricky
        vocab = {idx: bytes([idx]) for idx in range(256)}
        for (p0, p1), idx in self.merges.items():
            vocab[idx] = vocab[p0] + vocab[p1]
        for special, idx in self.special_tokens.items():
            vocab[idx] = special.encode("utf-8")
        return vocab

def render_token(t: bytes) -> str:
    # Pretty print tokens for the .vocab file
    s = t.decode('utf-8', errors='replace')
    out = []
    for ch in s:
        if ch in ' \t\n\r': # visible controls
             out.append(repr(ch)[1:-1]) 
        else:
             out.append(ch)
    return "".join(out)