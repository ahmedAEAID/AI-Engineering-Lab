# 🌍 Transformer NMT Lab: Arabic-to-English

### A High-Performance Translation Engine Built from Scratch

This project is a professional implementation of the **Transformer** architecture (Attention Is All You Need) specifically optimized for **Arabic to English Neural Machine Translation (NMT)**. It features a complete pipeline from raw data handling to real-time inference and attention visualization.

## 🚀 Key Features

* **End-to-End Transformer**: Full implementation of Multi-Head Attention, Residual Connections, and Layer Normalization.
* **Arabic-Specific Processing**: Custom `WordLevel` tokenizers trained on the **OPUS-100** dataset to handle Arabic morphology effectively.
* **Dynamic Truncation & Padding**: Robust data pipeline that automatically handles varying sentence lengths and protects against out-of-memory errors.
* **Professional Validation Suite**: Integrated monitoring of **BLEU**, **WER** (Word Error Rate), and **CER** (Character Error Rate) using `torchmetrics`.
* **Inference Engine**: Dedicated translation script with greedy decoding for real-time model testing.

## 📂 Project Structure

```text
Transformer-NMT-From-Scratch/
├── src/                    # Core Modular Logic
│   ├── model.py            # Transformer Blocks (Encoder, Decoder, Attention)
│   ├── dataset.py          # Truncation, Masking & PyTorch DataLoaders
│   ├── tokenizer.py        # Tokenizer training & loading logic
│   └── config.py           # Centralized YAML Configuration parser
├── notebooks/              # Attention Visualizations & Interpretation
├── opus100_weights/        # Model checkpoints (.pt files)
├── runs/                   # TensorBoard Training Logs
├── config.yaml             # Hyperparameters (d_model, h, N, seq_len)
├── train.py                # Main training loop with metric tracking
└── translate.py            # Interactive Inference (Translator) script

```

## 🛠️ Installation & Setup

This project uses `uv` for lightning-fast dependency management.

```bash
# 1. Clone the repository
git clone https://github.com/ahmedAEAID/AI-Engineering-Lab.git
cd AI-Engineering-Lab/Transformer-NMT-From-Scratch

# 2. Sync dependencies and create virtual environment
uv sync

# 3. Activate environment
.venv\Scripts\activate  # Windows
source .venv/bin/activate  # Linux/Mac

```

## 📈 Training & Monitoring

The training loop is integrated with **TensorBoard**. You can monitor loss curves and translation metrics (BLEU) in real-time.

```bash
# Start Training
uv run train.py

```

To view logs:

```bash
tensorboard --logdir runs

```

## 🧪 Inference (Translate Arabic to English)

Once trained, use the inference script to translate custom sentences:

```bash
uv run translate.py

```

**Example:**

> **Input:** "الذكاء الاصطناعي يغير العالم."
> **Output:** "Artificial intelligence is changing the world."

## 📊 Technical Specifications

| Parameter | Value |
| --- | --- |
| **Model Dimension ()** | 512 |
| **Heads ()** | 8 |
| **Layers ()** | 6 |
| **Feed-Forward ()** | 2048 |
| **Sequence Length** | 350+ (Configurable) |
| **Dataset** | OPUS-100 (Ar-En) |

## 📚 References & Credits

* **Umar Jamil**: This implementation is heavily inspired by Umar Jamil's deep-dive into the Transformer architecture. His pedagogical approach to "Coding a Transformer from Scratch" served as a primary reference for the model's modularity.
* **Vaswani, A. et al.**: "Attention Is All You Need" (2017) — The foundational paper for this project.
* **OPUS-100 Dataset**: Multilingual corpus used for training, provided by the OPUS project and accessible via Hugging Face.

---

**Author:** [Ahmed AEAID](https://github.com/ahmedAEAID)

**Lab:** AI Engineering Lab

