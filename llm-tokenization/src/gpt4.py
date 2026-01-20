# src/gpt4.py
import tiktoken
import regex as re
from src.regex import RegexTokenizer
from utils.common import get_stats, merge

def bpe(mergeable_ranks, token, max_rank):
    """
    Helper function to reconstruct the merge tree from ranks.
    """
    parts = [bytes([b]) for b in token]
    while True:
        min_idx = None
        min_rank = None
        for i, pair in enumerate(zip(parts[:-1], parts[1:])):
            rank = mergeable_ranks.get(pair[0] + pair[1])
            if rank is not None and (min_rank is None or rank < min_rank):
                min_idx = i
                min_rank = rank
        if min_rank is None or (max_rank is not None and min_rank >= max_rank):
            break
        assert min_idx is not None
        parts = parts[:min_idx] + [parts[min_idx] + parts[min_idx + 1]] + parts[min_idx + 2:]
    return parts

def recover_merges(mergeable_ranks):
    """
    Recover the raw merges from the tiktoken ranks dictionary.
    """
    merges = {}
    for token, rank in mergeable_ranks.items():
        if len(token) == 1:
            continue
        pair = tuple(bpe(mergeable_ranks, token, max_rank=rank))
        assert len(pair) == 2
        ix0 = mergeable_ranks[pair[0]]
        ix1 = mergeable_ranks[pair[1]]
        merges[(ix0, ix1)] = rank
    return merges

# Official GPT-4 Special Tokens
GPT4_SPECIAL_TOKENS = {
    '<|endoftext|>': 100257,
    '<|fim_prefix|>': 100258,
    '<|fim_middle|>': 100259,
    '<|fim_suffix|>': 100260,
    '<|endofprompt|>': 100276
}

class GPT4Tokenizer(RegexTokenizer):
    def __init__(self, special_tokens=None):
        super().__init__()
        # 1. Load official GPT-4 merges/ranks
        enc = tiktoken.get_encoding("cl100k_base")
        self.merges = recover_merges(enc._mergeable_ranks)
        
        # Handle byte shuffling
        self.byte_shuffle = {i: enc._mergeable_ranks[bytes([i])] for i in range(256)}
        self.inverse_byte_shuffle = {v: k for k, v in self.byte_shuffle.items()}
        
        # 2. Setup Special Tokens
        # Use provided special tokens or default to GPT-4's
        self.special_tokens = special_tokens if special_tokens else GPT4_SPECIAL_TOKENS
        self.inverse_special_tokens = {v: k for k, v in self.special_tokens.items()}
        
        # Create regex pattern for special tokens
        if self.special_tokens:
            self.special_pattern = "(" + "|".join(re.escape(k) for k in self.special_tokens.keys()) + ")"
        else:
            self.special_pattern = None

        # Rebuild vocab
        self.vocab = self._build_vocab()

    def _encode_chunk(self, text_bytes):
        # Internal helper: Encode normal text bytes using BPE
        ids = [self.byte_shuffle[b] for b in text_bytes]
        while len(ids) >= 2:
            stats = get_stats(ids)
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            idx = self.merges[pair]
            ids = merge(ids, pair, idx)
        return ids

    def _encode_ordinary_text(self, text):
        """
        Encodes 'normal' text using GPT-4 regex splitting + BPE.
        """
        text_chunks = self.compiled_pattern.findall(text)
        ids = []
        for chunk in text_chunks:
            chunk_bytes = chunk.encode("utf-8")
            chunk_ids = self._encode_chunk(chunk_bytes)
            ids.extend(chunk_ids)
        return ids

    def encode(self, text):
        # If no special tokens logic needed
        if not self.special_pattern:
            return self._encode_ordinary_text(text)

        # Split text by special tokens first
        parts = re.split(self.special_pattern, text)
        ids = []
        
        for part in parts:
            if part in self.special_tokens:
                # It's a special token -> append its ID directly
                ids.append(self.special_tokens[part])
            elif part:
                # It's normal text -> encode using BPE
                ids.extend(self._encode_ordinary_text(part))
        
        return ids

    def decode(self, ids):
        decoded_parts = []
        current_bytes = []

        for idx in ids:
            if idx in self.inverse_special_tokens:
                # Flush previous normal bytes if any
                if current_bytes:
                    text_bytes = b"".join(self.vocab[i] for i in current_bytes)
                    # Unshuffle
                    text_bytes = bytes(self.inverse_byte_shuffle[b] for b in text_bytes)
                    decoded_parts.append(text_bytes.decode("utf-8", errors="replace"))
                    current_bytes = []
                
                # Append special token string
                decoded_parts.append(self.inverse_special_tokens[idx])
            else:
                # Collect normal token
                current_bytes.append(idx)

        # Flush remaining bytes
        if current_bytes:
            text_bytes = b"".join(self.vocab[i] for i in current_bytes)
            text_bytes = bytes(self.inverse_byte_shuffle[b] for b in text_bytes)
            decoded_parts.append(text_bytes.decode("utf-8", errors="replace"))

        return "".join(decoded_parts)

    def _build_vocab(self):
        # Override to include special tokens in vocab structure if needed
        vocab = {idx: bytes([idx]) for idx in range(256)}
        for (p0, p1), idx in self.merges.items():
            vocab[idx] = vocab[p0] + vocab[p1]
        # (Optional) Special tokens are usually strings, not bytes, 
        # but we can add them as utf-8 bytes for consistency in vocab dict
        for token_str, idx in self.special_tokens.items():
            vocab[idx] = token_str.encode("utf-8")
        return vocab