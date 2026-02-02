import yaml
from pathlib import Path
import os

def get_env_base_path():
    try:
        from google.colab import drive
        # If in Colab, mount Drive if not already mounted
        if not Path('/content/drive').exists():
            drive.mount('/content/drive')
        return Path('/content/drive/MyDrive/Transformer-NMT-From-Scratch')
    except ImportError:
        # If Local, use current directory
        return Path('.')

def get_config(config_path="config.yaml"):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    # Use the helper function to get the base path
    base_path = get_env_base_path()
    
    # Construct the full model storage path
    folder_name = f"{cfg['data']['datasource']}_{cfg['storage']['model_folder']}"
    model_storage_path = base_path / folder_name
    
    # Create the directory if it doesn't exist
    model_storage_path.mkdir(parents=True, exist_ok=True)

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
        "experiment_name": cfg['training']['experiment_name'],
        "model_folder_path": str(model_storage_path)
    }

def get_weights_file_path(config, epoch: str):
    model_filename = f"{config['model_basename']}{epoch}.pt"
    return str(Path(config['model_folder_path']) / model_filename)

def latest_weights_file_path(config):
    model_folder = config['model_folder_path']
    model_filename = f"{config['model_basename']}*"
    weights_files = list(Path(model_folder).glob(model_filename))
    if len(weights_files) == 0:
        parent_model_folder = Path("..") / model_folder
        if parent_model_folder.exists():
            weights_files = list(parent_model_folder.glob(model_filename))
            if len(weights_files) > 0:
                print(f"📍 Found weights in parent directory: {parent_model_folder}")

    if len(weights_files) == 0:
        return None
    weights_files.sort()
    return str(weights_files[-1])