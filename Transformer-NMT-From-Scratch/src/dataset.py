import torch
from torch.utils.data import Dataset, DataLoader, random_split
from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.trainers import WordLevelTrainer
from tokenizers.pre_tokenizers import Whitespace
from pathlib import Path

def causal_mask(size):
    mask = torch.triu(torch.ones((1, size, size)), diagonal=1).type(torch.int)
    return mask == 0

class BilingualDataset(Dataset):
    def __init__(self, ds, tokenizer_src, tokenizer_tgt, src_lang, tgt_lang, seq_len):
        super().__init__()
        self.ds, self.tokenizer_src, self.tokenizer_tgt = ds, tokenizer_src, tokenizer_tgt
        self.src_lang, self.tgt_lang, self.seq_len = src_lang, tgt_lang, seq_len
        self.sos = torch.tensor([tokenizer_tgt.token_to_id("[SOS]")], dtype=torch.int64)
        self.eos = torch.tensor([tokenizer_tgt.token_to_id("[EOS]")], dtype=torch.int64)
        self.pad = torch.tensor([tokenizer_tgt.token_to_id("[PAD]")], dtype=torch.int64)

    def __len__(self): return len(self.ds)

    def __getitem__(self, idx):
        pair = self.ds[idx]['translation']
        src_tokens = self.tokenizer_src.encode(pair[self.src_lang]).ids
        tgt_tokens = self.tokenizer_tgt.encode(pair[self.tgt_lang]).ids

        enc_pad = self.seq_len - len(src_tokens) - 2
        dec_pad = self.seq_len - len(tgt_tokens) - 1

        encoder_input = torch.cat([self.sos, torch.tensor(src_tokens, dtype=torch.int64), self.eos, self.pad.repeat(enc_pad)])
        decoder_input = torch.cat([self.sos, torch.tensor(tgt_tokens, dtype=torch.int64), self.pad.repeat(dec_pad)])
        label = torch.cat([torch.tensor(tgt_tokens, dtype=torch.int64), self.eos, self.pad.repeat(dec_pad)])

        return {
            "encoder_input": encoder_input,
            "decoder_input": decoder_input,
            "encoder_mask": (encoder_input != self.pad).unsqueeze(0).unsqueeze(0).int(),
            "decoder_mask": (decoder_input != self.pad).unsqueeze(0).int() & causal_mask(self.seq_len),
            "label": label,
            "src_text": pair[self.src_lang],
            "tgt_text": pair[self.tgt_lang]
        }

def get_or_build_tokenizer(config, ds, lang):
    path = Path(config['tokenizer_file'].format(lang))
    if not path.exists():
        tokenizer = Tokenizer(WordLevel(unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()
        trainer = WordLevelTrainer(special_tokens=["[UNK]", "[PAD]", "[SOS]", "[EOS]"], min_frequency=2)
        tokenizer.train_from_iterator((item['translation'][lang] for item in ds), trainer=trainer)
        tokenizer.save(str(path))
    else: tokenizer = Tokenizer.from_file(str(path))
    return tokenizer

def get_ds(config):
    ds_raw = load_dataset(config['datasource'], f"{config['lang_src']}-{config['lang_tgt']}", split="train").select(range(5000))
    tokenizer_src = get_or_build_tokenizer(config, ds_raw, config['lang_src'])
    tokenizer_tgt = get_or_build_tokenizer(config, ds_raw, config['lang_tgt'])
    
    train_ds_raw, val_ds_raw = random_split(ds_raw, [0.9, 0.1])
    train_ds = BilingualDataset(train_ds_raw, tokenizer_src, tokenizer_tgt, config['lang_src'], config['lang_tgt'], config['seq_len'])
    val_ds = BilingualDataset(val_ds_raw, tokenizer_src, tokenizer_tgt, config['lang_src'], config['lang_tgt'], config['seq_len'])
    
    return DataLoader(train_ds, config['batch_size'], shuffle=True), DataLoader(val_ds, 1), tokenizer_src, tokenizer_tgt