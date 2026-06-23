# 👁️ Vision Transformer (ViT): From Scratch

![PyTorch](https://img.shields.io/badge/PyTorch-Deep_Learning-red?logo=pytorch)
![Computer Vision](https://img.shields.io/badge/Computer_Vision-ViT-blue)
![Paper Implementation](https://img.shields.io/badge/Implementation-An_Image_is_Worth_16x16_Words-yellow)

## 📌 Overview
For years, computer vision was dominated by Convolutional Neural Networks (CNNs), relying heavily on strong inductive biases like translation equivariance and locality. This project serves as an interactive deep-dive into the **Vision Transformer (ViT)** architecture, demonstrating how treating an image simply as a sequence of flattened patches—exactly like words in NLP—can achieve state-of-the-art representation learning.

This directory contains a complete, highly modular PyTorch implementation of ViT built entirely from scratch, trained here on the MNIST dataset as a proof of concept for pure self-attention in vision tasks.



## 🧠 Architectural Insights (From the Paper)

Building this from scratch required careful handling of several non-obvious engineering and mathematical details based on the original ViT research:

* **Zero Inductive Bias:** Unlike CNNs, the ViT is completely "blind" to the 2D geography of an image. Position embeddings are initialized as purely random 1D sequences. The model must learn from scratch that patch 1 is adjacent to patch 2. 
* **Scaling Dynamics:** Decreasing the patch size (e.g., from 32x32 to 16x16) drastically increases the effective sequence length, yielding robust improvements in accuracy at the cost of $O(N^2)$ computational complexity. Compute capacity is a far better predictor of performance than raw parameter count.
* **High-Resolution Fine-Tuning:** When fine-tuning at a higher resolution (e.g., jumping from 224 to 384), 1D position embeddings lose their meaning. The solution involves reshaping them into a 2D grid, performing bicubic 2D interpolation, and flattening them back to seamlessly preserve spatial relationships.
* **Optimization Anomalies:** While CV heavily favors SGD, pre-training a ViT requires Adam combined with highly aggressive Weight Decay (0.1) as a crucial regularizer to prevent the massive capacity of the Transformer from overfitting.
* **[CLS] Token vs. Global Average Pooling:** This implementation utilizes the standard `[CLS]` token to aggregate information. While GAP can work, empirical dynamics show it requires a drastically lower learning rate to achieve convergence.

## 📊 Model Architecture (MNIST Implementation)

This specific implementation adapts the ViT architecture for the **MNIST** dataset:
1.  **Patch Embedding:** Splits the **28x28** image into **7x7** patches, flattens them, and linearly projects them into an embedding space. A learnable `[CLS]` token and position embeddings are added.
2.  **Transformer Encoder:** A sequence of blocks containing Multi-Head Self-Attention and an MLP (Feed Forward) network, utilizing Layer Normalization and residual connections. 
3.  **Classification Head:** Extracts the representation of the `[CLS]` token from the encoder's output and passes it through a linear layer to output class probabilities (Digits 0-9).


### 🔍 Detailed Computation Graph

<details>
<summary><b>👉 Click here to expand the full Tensor Flow & Computation Graph</b></summary>

<br>
<p align="center">
  <img src="assets/vit_clean_architecture.png" alt="ViT Computation Graph showing exact tensor dimensions" width="70%">
</p>
<p align="center">
  <em>Figure 1: Complete forward pass visualization showing tensor transformations from the 28x28 input image to the 10-class output.</em>
</p>

</details>

## 📂 Project Structure

```text
vision-transformer-from-scratch/
├── assets/                  # Contains architecture diagrams and generated computation graphs
├── models/                  
│   ├── __init__.py
│   └── vit.py               # Core classes: PatchEmbedding, TransformerEncoderBlock, VisionTransformer
├── config.py                # Centralized hyperparameters (Batch size, LR, embedding dim, etc.)
├── data_setup.py            # MNIST dataset preparation and DataLoader creation
├── engine.py                # Training and validation step functions
├── train.py                 # Main execution script
├── requirements.txt         # Project-specific dependencies
└── README.md                # Documentation

```

## 🚀 Installation & Setup

Since this project is part of the broader AI Engineering Lab, navigate to this specific directory after cloning the main repository:

```bash
# 1. Clone the main lab repository (if not already done)
git clone [https://github.com/ahmedAEAID/AI-Engineering-Lab.git](https://github.com/ahmedAEAID/AI-Engineering-Lab.git)
cd AI-Engineering-Lab/vision-transformer-from-scratch

# 2. Install dependencies
pip install -r requirements.txt

```

## ⚙️ Usage & Experimentation

To start training the model, run the `train.py` script. It will automatically download the MNIST dataset, initialize the ViT model, and begin the training loop.

```bash
python train.py

```

### Customizing Hyperparameters

To experiment with scaling dynamics (as discussed in the paper insights), open `config.py` and adjust the variables. You can easily test how changing the `PATCH_SIZE` or `NUM_HEADS` affects convergence and performance.

```python
# Example configurations in config.py
BATCH_SIZE = 64
IMAGE_SIZE = 28
PATCH_SIZE = 7
EMBEDDING_DIM = 64
NUM_HEADS = 4
NUM_TRANSFORMER_BLOCKS = 4
NUM_EPOCHS = 10

```

## 🔮 Future Work

While this implementation focuses on standard supervised training, the purely sequence-based nature of ViT opens the door to **Self-Supervised Learning**. Future iterations may explore Masked Patch Prediction (mimicking BERT's masked language modeling), paving the way for frameworks like Masked Autoencoders (MAE).

