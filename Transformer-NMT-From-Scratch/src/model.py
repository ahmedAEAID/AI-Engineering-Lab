import torch
import torch.nn as nn
import math

class InputEmbeddings(nn.Module):
    def __init__(self, d_model: int, vocab_size: int):
        super().__init__()
        self.d_model = d_model
        self.lut = nn.Embedding(vocab_size, d_model)

    def forward(self, x):
        return self.lut(x) * math.sqrt(self.d_model)

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :].requires_grad_(False)
        return self.dropout(x)

class LayerNormalization(nn.Module):
    def __init__(self, eps: float = 10**-6):
        super().__init__()
        self.eps = eps
        self.alpha = nn.Parameter(torch.ones(1))
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        return self.alpha * (x - mean) / (std + self.eps) + self.bias

class FeedForwardBlock(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__()
        self.linear_1 = nn.Linear(d_model, d_ff)
        self.dropout = nn.Dropout(dropout)
        self.linear_2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        return self.linear_2(self.dropout(torch.relu(self.linear_1(x))))

class MultiHeadAttention(nn.Module):
    def __init__(self, heads: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.h = heads
        assert d_model % heads == 0
        self.d_k = d_model // heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, mask=None):
        query = self.w_q(q).view(q.shape[0], -1, self.h, self.d_k).transpose(1, 2)
        key = self.w_k(k).view(k.shape[0], -1, self.h, self.d_k).transpose(1, 2)
        value = self.w_v(v).view(v.shape[0], -1, self.h, self.d_k).transpose(1, 2)

        scores = (query @ key.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attn = self.dropout(torch.softmax(scores, dim=-1))
        x = (attn @ value).transpose(1, 2).contiguous().view(q.shape[0], -1, self.d_model)
        self.attn_scores = attn
        return self.w_o(x)

class ResidualConnection(nn.Module):
    def __init__(self, dropout: float):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = LayerNormalization()

    def forward(self, x, sublayer):
        return x + self.dropout(sublayer(self.norm(x)))

class EncoderBlock(nn.Module):
    def __init__(self, self_attn: MultiHeadAttention, ff: FeedForwardBlock, dropout: float):
        super().__init__()
        self.self_attn = self_attn
        self.ff = ff
        self.res = nn.ModuleList([ResidualConnection(dropout) for _ in range(2)])

    def forward(self, x, mask):
        x = self.res[0](x, lambda x: self.self_attn(x, x, x, mask))
        x = self.res[1](x, self.ff)
        return x

class Encoder(nn.Module):
    def __init__(self, layers: nn.ModuleList):
        super().__init__()
        self.layers = layers
        self.norm = LayerNormalization()

    def forward(self, x, mask):
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)

class DecoderBlock(nn.Module):
    def __init__(self, self_attn: MultiHeadAttention, cross_attn: MultiHeadAttention, ff: FeedForwardBlock, dropout: float):
        super().__init__()
        self.self_attn = self_attn
        self.cross_attn = cross_attn
        self.ff = ff
        self.res = nn.ModuleList([ResidualConnection(dropout) for _ in range(3)])

    def forward(self, x, enc_out, src_mask, tgt_mask):
        x = self.res[0](x, lambda x: self.self_attn(x, x, x, tgt_mask))
        x = self.res[1](x, lambda x: self.cross_attn(x, enc_out, enc_out, src_mask))
        x = self.res[2](x, self.ff)
        return x

class Decoder(nn.Module):
    def __init__(self, layers: nn.ModuleList):
        super().__init__()
        self.layers = layers
        self.norm = LayerNormalization()

    def forward(self, x, enc_out, src_mask, tgt_mask):
        for layer in self.layers:
            x = layer(x, enc_out, src_mask, tgt_mask)
        return self.norm(x)

class Transformer(nn.Module):
    def __init__(self, encoder, decoder, src_embed, tgt_embed, src_pos, tgt_pos, projection):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_embed = src_embed
        self.tgt_embed = tgt_embed
        self.src_pos = src_pos
        self.tgt_pos = tgt_pos
        self.projection = projection

    def encode(self, src, mask):
        return self.encoder(self.src_pos(self.src_embed(src)), mask)

    def decode(self, enc_out, src_mask, tgt, tgt_mask):
        return self.decoder(self.tgt_pos(self.tgt_embed(tgt)), enc_out, src_mask, tgt_mask)

    def project(self, x):
        return self.projection(x)

def build_transformer(src_vocab: int, tgt_vocab: int, src_seq_len: int, tgt_seq_len: int, d_model: int=512, N: int=6, h: int=8, dropout: float=0.1, d_ff: int=2048) -> Transformer:
    src_embed = InputEmbeddings(d_model, src_vocab)
    tgt_embed = InputEmbeddings(d_model, tgt_vocab)
    src_pos = PositionalEncoding(d_model, dropout, src_seq_len)
    tgt_pos = PositionalEncoding(d_model, dropout, tgt_seq_len)
    
    enc_layers = nn.ModuleList([EncoderBlock(MultiHeadAttention(h, d_model, dropout), FeedForwardBlock(d_model, d_ff, dropout), dropout) for _ in range(N)])
    dec_layers = nn.ModuleList([DecoderBlock(MultiHeadAttention(h, d_model, dropout), MultiHeadAttention(h, d_model, dropout), FeedForwardBlock(d_model, d_ff, dropout), dropout) for _ in range(N)])
    
    model = Transformer(Encoder(enc_layers), Decoder(dec_layers), src_embed, tgt_embed, src_pos, tgt_pos, nn.Linear(d_model, tgt_vocab))
    for p in model.parameters():
        if p.dim() > 1: nn.init.xavier_uniform_(p)
    return model