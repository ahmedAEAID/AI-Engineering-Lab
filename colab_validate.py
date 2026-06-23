"""
Colab / GPU validation for the from-scratch models in this repo.

Run on a Colab GPU runtime:
    !git clone https://github.com/ahmedAEAID/AI-Engineering-Lab.git
    %cd AI-Engineering-Lab
    !pip install -q torch torchvision tokenizers datasets torchmetrics
    !python colab_validate.py

It checks correctness (forward/backward shapes, residual highway) and runs a
short real training so you can confirm loss decreases and the ViT fix helps.
"""
import os
import sys
import torch
from torch import nn

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
HERE = os.path.dirname(os.path.abspath(__file__))


def banner(msg):
    print(f"\n{'=' * 60}\n{msg}\n{'=' * 60}")


# --------------------------------------------------------------------------
# 1. Vision Transformer: correctness + 2-epoch MNIST sanity train
# --------------------------------------------------------------------------
def validate_vit():
    banner("VISION TRANSFORMER (from scratch)")
    vit_dir = os.path.join(HERE, "vision-transformer-from-scratch")
    sys.path.insert(0, vit_dir)
    import config
    from models.vit import VisionTransformer, TransformerEncoderBlock
    from data_setup import create_dataloaders
    from engine import train_step, val_step

    # Correctness: a single block must behave like input + bounded update (residual present)
    block = TransformerEncoderBlock(64, 4, 128)
    inp = torch.randn(2, 17, 64)
    rel = (block(inp) - inp).norm() / inp.norm()
    assert rel < 1.5, f"residual highway missing? relative change={rel:.2f}"
    print(f"[correctness] residual highway present (relative change {rel:.3f})")

    model = VisionTransformer(
        num_channels=config.NUM_CHANNELS, patch_size=config.PATCH_SIZE,
        embedding_dim=config.EMBEDDING_DIM, num_heads=config.NUM_HEADS,
        num_transformer_blocks=config.NUM_TRANSFORMER_BLOCKS, mlp_dim=config.MLP_DIM,
        num_classes=config.NUM_CLASSES, num_patches=config.NUM_PATCHES,
    ).to(DEVICE)

    train_loader, val_loader = create_dataloaders()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)

    print("[train] 2-epoch MNIST sanity run (expect val accuracy to climb well above 0.10)...")
    va_acc = 0.0
    for epoch in range(2):
        tr_loss, tr_acc = train_step(model, train_loader, criterion, optimizer, DEVICE)
        va_loss, va_acc = val_step(model, val_loader, criterion, DEVICE)
        print(f"  epoch {epoch}: train_loss {tr_loss:.4f} acc {tr_acc:.4f} | "
              f"val_loss {va_loss:.4f} acc {va_acc:.4f}")
    assert va_acc > 0.90, f"ViT val accuracy too low ({va_acc:.3f}) - investigate"
    print(f"[PASS] ViT reached {va_acc:.3f} val accuracy in 2 epochs")
    sys.path.remove(vit_dir)


# --------------------------------------------------------------------------
# 2. NMT Transformer: build (9-arg call) + forward + a few training steps
# --------------------------------------------------------------------------
def validate_nmt():
    banner("NMT TRANSFORMER (Attention Is All You Need, from scratch)")
    nmt_dir = os.path.join(HERE, "Transformer-NMT-From-Scratch")
    sys.path.insert(0, nmt_dir)
    from src.model import build_transformer

    def causal_mask(size):
        return torch.triu(torch.ones((1, size, size)), diagonal=1).type(torch.int) == 0

    src_vocab, tgt_vocab, seq = 50, 60, 12
    model = build_transformer(src_vocab, tgt_vocab, seq, seq, 64, 2, 4, 0.1, 128).to(DEVICE)
    print("[correctness] build_transformer accepted full config (9 args, matches translate.py)")

    src = torch.randint(0, src_vocab, (4, seq)).to(DEVICE)
    tgt = torch.randint(0, tgt_vocab, (4, seq)).to(DEVICE)
    label = torch.randint(0, tgt_vocab, (4, seq)).to(DEVICE)
    src_mask = torch.ones(4, 1, 1, seq).int().to(DEVICE)
    tgt_mask = causal_mask(seq).int().to(DEVICE)

    enc = model.encode(src, src_mask)
    proj = model.project(model.decode(enc, src_mask, tgt, tgt_mask))
    assert proj.shape == (4, seq, tgt_vocab), proj.shape
    print(f"[correctness] forward encode->project {tuple(proj.shape)} OK")

    # Overfit a single fixed batch: loss must drop sharply if backprop is wired correctly
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    first = last = None
    for step in range(30):
        out = model.project(model.decode(model.encode(src, src_mask), src_mask, tgt, tgt_mask))
        loss = loss_fn(out.view(-1, tgt_vocab), label.view(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if step == 0:
            first = loss.item()
        last = loss.item()
    print(f"[train] overfit one batch: loss {first:.3f} -> {last:.3f}")
    assert last < first * 0.5, "loss did not decrease - backprop/architecture issue"
    print("[PASS] NMT loss decreased (backprop path healthy)")
    sys.path.remove(nmt_dir)


if __name__ == "__main__":
    print(f"Device: {DEVICE}")
    validate_vit()
    validate_nmt()
    banner("ALL VALIDATIONS PASSED")
