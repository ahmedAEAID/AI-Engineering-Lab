import torch
import torch.nn as nn
import torchmetrics
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path

from src.config import get_config, get_weights_file_path, latest_weights_file_path
from src.model import build_transformer
from src.dataset import get_ds, causal_mask

def greedy_decode(model, source, source_mask, tokenizer_tgt, max_len, device):
    sos_idx = tokenizer_tgt.token_to_id('[SOS]')
    eos_idx = tokenizer_tgt.token_to_id('[EOS]')

    # Precompute the encoder output and reuse it for every token we get from the decoder
    encoder_output = model.encode(source, source_mask)
    # Initialize the decoder input with the sos token
    decoder_input = torch.empty(1, 1).fill_(sos_idx).type_as(source).to(device)
    
    while True:
        if decoder_input.size(1) == max_len:
            break

        # Build mask for the target (decoder input)
        decoder_mask = causal_mask(decoder_input.size(1)).type_as(source_mask).to(device)
        
        # Calculate the output of the decoder
        out = model.decode(encoder_output, source_mask, decoder_input, decoder_mask)

        # Get the next token
        prob = model.project(out[:, -1])
        _, next_word = torch.max(prob, dim=1)
        decoder_input = torch.cat([decoder_input, torch.empty(1, 1).type_as(source).fill_(next_word.item()).to(device)], dim=1)

        if next_word == eos_idx:
            break

    return decoder_input.squeeze(0)

def run_validation(model, validation_ds, tokenizer_src, tokenizer_tgt, max_len, device, print_msg, global_step, writer, num_examples=2):
    model.eval()
    count = 0

    source_texts = []
    expected = []
    predicted = []

    with torch.inference_mode():
        for batch in validation_ds:
            count += 1
            encoder_input = batch['encoder_input'].to(device)
            encoder_mask = batch['encoder_mask'].to(device)

            # Check batch size is 1 for validation
            assert encoder_input.size(0) == 1, "Batch size must be 1 for validation"

            model_out = greedy_decode(model, encoder_input, encoder_mask, tokenizer_tgt, max_len, device)

            source_text = batch['src_text'][0]
            target_text = batch['tgt_text'][0]
            model_out_text = tokenizer_tgt.decode(model_out.detach().cpu().numpy())

            # Cleanup special tokens from output
            model_out_text = model_out_text.replace('[PAD]', '').replace('[SOS]', '').replace('[EOS]', '').strip()

            source_texts.append(source_text)
            expected.append(target_text)
            predicted.append(model_out_text)

            # Print to console via tqdm.write
            print_msg('-'*80)
            print_msg(f"SOURCE:    {source_text}")
            print_msg(f"EXPECTED:  {target_text}")
            print_msg(f"PREDICTED: {model_out_text}")

            if count == num_examples:
                break

    if writer:
        # Compute and log metrics to TensorBoard
        # Character Error Rate
        metric_cer = torchmetrics.CharErrorRate()
        cer = metric_cer(predicted, expected)
        writer.add_scalar('validation/CER', cer, global_step)

        # Word Error Rate
        metric_wer = torchmetrics.WordErrorRate()
        wer = metric_wer(predicted, expected)
        writer.add_scalar('validation/WER', wer, global_step)

        # BLEU Score
        metric_bleu = torchmetrics.BLEUScore()
        bleu = metric_bleu(predicted, expected)
        writer.add_scalar('validation/BLEU', bleu, global_step)
        
        writer.flush()

def train_model(config):
    # Hardware acceleration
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
    
    # Preload weights if specified
    initial_epoch = 0
    global_step = 0
    if config['preload'] == 'latest':
        model_filename = latest_weights_file_path(config)
    elif config['preload']:
        model_filename = get_weights_file_path(config, config['preload'])
    else:
        model_filename = None

    if model_filename:
        print(f"Preloading model {model_filename}")
        state = torch.load(model_filename, weights_only=True)
        model.load_state_dict(state['model_state_dict'])
        initial_epoch = state['epoch'] + 1
        optimizer.load_state_dict(state['optimizer_state_dict'])
        global_step = state.get('global_step', 0)
    else:
        print("Starting training from scratch")

    Path(f"{config['datasource']}_{config['model_folder']}").mkdir(parents=True, exist_ok=True)

    for epoch in range(initial_epoch, config['num_epochs']):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch:02d}")
        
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
            
            # Logging
            writer.add_scalar('train/loss', loss.item(), global_step)
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})
            
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            
            global_step += 1
        
        # Run validation at the end of each epoch
        run_validation(
            model, val_loader, tokenizer_src, tokenizer_tgt, 
            config['seq_len'], device, lambda msg: pbar.write(msg), 
            global_step, writer
        )
        
        # Save checkpoint at end of epoch
        model_filename = get_weights_file_path(config, f"{epoch:02d}")
        torch.save({
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'epoch': epoch,
            'global_step': global_step
        }, model_filename)

if __name__ == "__main__":
    cfg = get_config()
    train_model(cfg)