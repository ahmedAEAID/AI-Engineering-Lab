import yaml
from pathlib import Path

def get_config(config_path="config.yaml"):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    
    # Flattening for compatibility with the original logic
    return {
        "batch_size": cfg['training']['batch_size'],
        "num_epochs": cfg['training']['num_epochs'],
        "lr": cfg['training']['lr'],
        "seq_len": cfg['model']['seq_len'],
        "d_model": cfg['model']['d_model'],
        "d_ff": cfg['model']['d_ff'],
        "h": cfg['model']['h'],
        "N": cfg['model']['N'],
        "dropout": cfg['model']['dropout'],
        "datasource": cfg['data']['datasource'],
        "subset_num_samples": cfg['data']['subset_num_samples'],
        "lang_src": cfg['data']['lang_src'],
        "lang_tgt": cfg['data']['lang_tgt'],
        "model_folder": cfg['storage']['model_folder'],
        "model_basename": cfg['storage']['model_basename'],
        "preload": cfg['training']['preload'],
        "tokenizer_file": cfg['data']['tokenizer_file'],
        "experiment_name": cfg['training']['experiment_name']
    }

def get_weights_file_path(config, epoch: str):
    model_folder = f"{config['datasource']}_{config['model_folder']}"
    model_filename = f"{config['model_basename']}{epoch}.pt"
    return str(Path('.') / model_folder / model_filename)

def latest_weights_file_path(config):
    model_folder = f"{config['datasource']}_{config['model_folder']}"
    model_filename = f"{config['model_basename']}*"
    weights_files = list(Path(model_folder).glob(model_filename))
    if len(weights_files) == 0:
        return None
    weights_files.sort()
    return str(weights_files[-1])