import torch
import torch.nn as nn
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
from src.config import get_config, get_weights_file_path, latest_weights_file_path
from src.model import build_transformer
from src.dataset import get_ds, causal_mask

def greedy_decode(model, source, mask, tokenizer_tgt, max_len, device):
    sos_idx = tokenizer_tgt.token_to_id('[SOS]')
    eos_idx = tokenizer_tgt.token_to_id('[EOS]')
    enc_out = model.encode(source, mask)
    dec_in = torch.empty(1, 1).fill_(sos_idx).type_as(source).to(device)
    while dec_in.size(1) < max_len:
        mask_dec = causal_mask(dec_in.size(1)).to(device)
        out = model.decode(enc_out, mask, dec_in, mask_dec)
        prob = model.project(out[:, -1])
        next_word = torch.max(prob, dim=1)[1].item()
        dec_in = torch.cat([dec_in, torch.empty(1, 1).fill_(next_word).type_as(source)], dim=1)
        if next_word == eos_idx: break
    return dec_in.squeeze(0)

def train_model(config):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    train_loader, val_loader, tokenizer_src, tokenizer_tgt = get_ds(config)
    model = build_transformer(
        tokenizer_src.get_vocab_size(), 
        tokenizer_tgt.get_vocab_size(), 
        config['seq_len'], 
        config['seq_len'], 
        config['d_model'],
        config['N'],
        config['h'],
        config['dropout'],
        config['d_ff']
    ).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'], eps=1e-9)
    loss_fn = nn.CrossEntropyLoss(ignore_index=tokenizer_tgt.token_to_id('[PAD]'), label_smoothing=0.1).to(device)
    writer = SummaryWriter(config['experiment_name'])
    
    Path(f"{config['datasource']}_{config['model_folder']}").mkdir(parents=True, exist_ok=True)

    for epoch in range(config['num_epochs']):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
        for batch in pbar:
            enc_in = batch['encoder_input'].to(device)
            dec_in = batch['decoder_input'].to(device)
            label = batch['label'].to(device)
            enc_mask = batch['encoder_mask'].to(device)
            dec_mask = batch['decoder_mask'].to(device)
            
            enc_out = model.encode(enc_in, enc_mask)
            dec_out = model.decode(enc_out, enc_mask, dec_in, dec_mask)
            out = model.project(dec_out)
            
            loss = loss_fn(out.view(-1, tokenizer_tgt.get_vocab_size()), label.view(-1))
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})
        
        # Save Model
        torch.save({
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'epoch': epoch
        }, get_weights_file_path(config, f"{epoch:02d}"))

if __name__ == "__main__":
    cfg = get_config()
    train_model(cfg)