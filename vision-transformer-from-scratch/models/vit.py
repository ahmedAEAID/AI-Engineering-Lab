# models/vit.py
import torch
from torch import nn

class PatchEmbedding(nn.Module):
    def __init__(self, num_channels, patch_size, embedding_dim, num_patches):
        super(PatchEmbedding, self).__init__()
        self.num_channels = num_channels
        self.patch_size = patch_size
        self.embedding_dim = embedding_dim
        self.projection = nn.Conv2d(num_channels, embedding_dim, kernel_size=patch_size, stride=patch_size)
        self.flatten = nn.Flatten(start_dim=2, end_dim=3)
        self.cls_token = nn.Parameter(torch.randn(1, 1, embedding_dim))
        self.position_embedding = nn.Parameter(torch.randn(1, num_patches + 1, embedding_dim))

    def forward(self, x):
        x = self.projection(x)
        x = self.flatten(x)
        x = x.transpose(-1, -2)
        cls_token = self.cls_token.repeat(x.shape[0], 1, 1)
        x = torch.cat([cls_token, x], dim=1)
        x = x + self.position_embedding
        return x

class TransformerEncoderBlock(nn.Module):
    def __init__(self, embedding_dim, num_heads, mlp_dim):
        super(TransformerEncoderBlock, self).__init__()
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.mlp_dim = mlp_dim
        self.multi_head_attention = nn.MultiheadAttention(embedding_dim, num_heads, batch_first=True)
        self.layer_norm1 = nn.LayerNorm(embedding_dim)
        self.layer_norm2 = nn.LayerNorm(embedding_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, mlp_dim),
            nn.GELU(),
            nn.Linear(mlp_dim, embedding_dim)
        )

    def forward(self, x):
        # Pre-norm self-attention with a residual (skip) connection
        attn_input = self.layer_norm1(x)
        attn_output, _ = self.multi_head_attention(attn_input, attn_input, attn_input)
        x = x + attn_output
        # Pre-norm MLP block with a residual (skip) connection
        x = x + self.mlp(self.layer_norm2(x))
        return x

class MLPhead(nn.Module):
    def __init__(self, embedding_dim, mlp_dim, num_classes):
        super(MLPhead, self).__init__()
        self.embedding_dim = embedding_dim
        self.num_classes = num_classes
        self.mlp_dim = mlp_dim
        self.layer_norm = nn.LayerNorm(embedding_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, mlp_dim),
            nn.GELU(),
            nn.Linear(mlp_dim, num_classes)
        )

    def forward(self, x):
        x = x[:, 0]
        x = self.layer_norm(x)
        x = self.mlp(x)
        return x

class VisionTransformer(nn.Module):
    def __init__(self, num_channels, patch_size, embedding_dim, num_heads, num_transformer_blocks, mlp_dim, num_classes, num_patches):
        super(VisionTransformer, self).__init__()
        self.patch_embedding = PatchEmbedding(num_channels, patch_size, embedding_dim, num_patches)
        self.transformer_encoder = nn.Sequential(
            *[TransformerEncoderBlock(embedding_dim, num_heads, mlp_dim) for _ in range(num_transformer_blocks)]
        )
        self.mlp_head = MLPhead(embedding_dim, mlp_dim, num_classes)

    def forward(self, x):
        x = self.patch_embedding(x)
        x = self.transformer_encoder(x)
        x = self.mlp_head(x)
        return x