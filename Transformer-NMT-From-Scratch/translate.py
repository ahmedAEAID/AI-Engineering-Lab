import torch
from src.config import get_config, latest_weights_file_path
from src.model import build_transformer
from src.dataset import get_ds
from train import greedy_decode

def translate(input_text: str):
    config = get_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, tokenizer_src, tokenizer_tgt = get_ds(config)
    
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

    model_path = latest_weights_file_path(config)
    if model_path:
        state = torch.load(model_path, map_location=device, weights_only=True)
        model.load_state_dict(state['model_state_dict'])
        print(f"Loaded weights from {model_path}")
    else:
        print("No weights found!")
        return

    model.eval()
    with torch.inference_mode():
        source = tokenizer_src.encode(input_text).ids
        source = torch.cat([
            torch.tensor([tokenizer_src.token_to_id('[SOS]')], dtype=torch.int64),
            torch.tensor(source, dtype=torch.int64),
            torch.tensor([tokenizer_src.token_to_id('[EOS]')], dtype=torch.int64)
        ]).unsqueeze(0).to(device)
        mask = (source != tokenizer_src.token_to_id('[PAD]')).unsqueeze(0).unsqueeze(0).int().to(device)

        out = greedy_decode(model, source, mask, tokenizer_tgt, config['seq_len'], device)
        print(f"\nSource: {input_text}\nPrediction: {tokenizer_tgt.decode(out.cpu().numpy())}")

if __name__ == "__main__":
    txt = input("Enter Arabic text: ")
    translate(txt)