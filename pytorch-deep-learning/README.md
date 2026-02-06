# 🔥 PyTorch Deep Learning Journey

This directory documents the process of building, training, and evaluating Neural Networks from scratch, now organized by module for better navigation.

## 📚 Notebooks & Modules Overview

| # | Module | Description | Path |
| --- | --- | --- | --- |
| **01** | **Workflow Fundamentals** | PyTorch Basics: Tensors, Autograd, and the standard training loop. | [`pytorch-ch01/`](https://www.google.com/search?q=pytorch-deep-learning/pytorch-ch01/) |
| **02** | **Neural Classification** | Binary & Multi-class classification, Non-linearity, and Decision Boundaries. | [`pytorch-ch02/`](https://www.google.com/search?q=pytorch-deep-learning/pytorch-ch02/) |
| **03** | **Computer Vision** | Building **CNNs (TinyVGG)** and training on FashionMNIST. | [`pytorch-ch03/`](https://www.google.com/search?q=pytorch-deep-learning/pytorch-ch03/) |
| **04** | **Custom Datasets** | Loading and transforming custom image data for PyTorch models. | [`pytorch-ch04/`](https://www.google.com/search?q=pytorch-deep-learning/pytorch-ch04/) |
| **05** | **Going Modular** | Turning notebook code into reusable **Python scripts (.py)**. | [`pytorch-ch05/`](https://www.google.com/search?q=pytorch-deep-learning/pytorch-ch05/) |

## 🏗️ Project Structure (Modular Version)

In **Module 05**, we transitioned from monolithic notebooks to a structured Python package:

* `data_setup.py`: Logic for downloading and preparing datasets.
* `model_builder.py`: PyTorch model definitions (e.g., TinyVGG).
* `engine.py`: Reusable training and testing functions.
* `utils.py`: Helper functions for saving models and plotting.
* `train.py`: The entry point to trigger the entire pipeline.

## 🛠️ Key Skills Learned

* **Model Architecture:** Subclassing `nn.Module`.
* **Training Loops:** Manual implementation of Forward pass, Loss, Backprop, and Optimization.
* **Production Focus:** Converting research notebooks into **modular, maintainable Python code**.
* **Evaluation:** Confusion Matrices, Loss Curves, and Accuracy metrics.

