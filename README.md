# 🧪 AI Engineering Lab

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep_Learning-red?logo=pytorch)
![Computer Vision](https://img.shields.io/badge/Computer_Vision-ViT-blue)
![Tiktoken](https://img.shields.io/badge/Tiktoken-BPE_Tokenization-lightgrey)
![Transformers](https://img.shields.io/badge/Transformers-NMT_Architecture-yellow)
![LangChain](https://img.shields.io/badge/LangChain-LLM_Framework-blue)
![LangGraph](https://img.shields.io/badge/LangGraph-Agentic_Workflows-orange)
![DSPy](https://img.shields.io/badge/DSPy-Prompt_Optimization-purple)
![LiveKit](https://img.shields.io/badge/LiveKit-Voice_Agents-black)
![License](https://img.shields.io/badge/License-MIT-green)

## 🚀 Overview
**AI Engineering Lab** is a comprehensive portfolio documenting the end-to-end journey of building modern AI systems. It covers the full spectrum from foundational **Deep Learning** and **NLP internals** to advanced **Generative AI** agents.

This repository serves as a practical reference for:
1.  **[Deep Learning (PyTorch)](pytorch-deep-learning/)**: Building Neural Networks and CNNs from scratch using PyTorch.
2.  **[Vision Transformer (ViT)](vision-transformer-from-scratch/)**: Implementing the Vision Transformer architecture entirely from scratch for image classification.
3.  **[LLM Internals (Tokenization)](llm-tokenization/)**: Building GPT-4 compatible BPE tokenizers from scratch.
4.  **[Transformer Architecture (NMT)](Transformer-NMT-From-Scratch/)**: Implementing "Attention Is All You Need" from scratch for Arabic-English translation.
5.  **[LLM Engineering (LangChain)](langchain-fundamentals/)**: Orchestrating chains and RAG pipelines with LangChain.
6.  **[Agentic Systems (LangGraph)](langgraph-agents/)**: Building stateful, multi-agent workflows with LangGraph.
7.  **[Prompt Optimization (DSPy)](dspy-optimization/)**: Compiling and optimizing prompts programmatically using DSPy.
8.  🎙️ **[LiveKit Voice Agent Mastery](https://github.com/ahmedAEAID/livekit-voice-agent-mastery)**: A dedicated sister-repository for building Real-Time Voice AI, multi-agent handoffs, and WebRTC RPC integrations.

## 📂 Project Structure

```text
AI-Engineering-Lab/
├── 🧠 pytorch-deep-learning/       # Neural Networks, Classification, & Computer Vision
│   ├── 01_workflow_fundamentals.ipynb
│   ├── 03_computer_vision_cnn.ipynb
│   └── ...
│
├── 👁️ vision-transformer-from-scratch/ # Vision Transformer built from scratch (MNIST)
│   ├── models/                     # Custom ViT architecture (Patch Embedding, Encoder, etc.)
│   ├── train.py                    # Training engine and model evaluation
│   └── assets/                     # Architecture diagrams and computation graphs
│
├── 🔠 llm-tokenization/            # BPE Tokenizer, GPT-4 Compatibility & Regex Split
│   ├── src/                        # Modular source code (Regex, GPT-4 Logic)
│   ├── tests/                      # Pytest suite with Arabic & Emoji support
│   └── demo.py                     # Live tokenizer usage example
│
├── 🏗️ Transformer-NMT-From-Scratch/ # Full Transformer implementation (Ar-En Translation)
│   ├── src/                        # Model, Tokenizer, and Dataset logic
│   ├── train.py                    # Training loop with TensorBoard integration
│   └── translate.py                # Inference script for translation
│
├── 🔗 langchain-fundamentals/      # Core LLM chains & Prompt Templates
│   └── 01_chains_and_prompts.ipynb
│
├── 🤖 langgraph-agents/            # Advanced Multi-Agent Systems & State Machines
│   ├── 03_agentic_patterns.ipynb
│   ├── 07_agentic_rag.ipynb
│   └── ...
│
├── 🎯 dspy-optimization/           # Declarative Prompt Optimization & Compilers
│   ├── 06_optimizers.ipynb
│   └── ...
│
├── .env.example                    # Template for API keys
├── requirements.txt                # Project dependencies
└── README.md                       # Main documentation

```

## 🛠️ Tech Stack

* **Deep Learning & CV:** PyTorch, TorchVision, TorchMetrics, Vision Transformers (ViT).
* **NLP & Transformers:** Custom Transformer Implementation, Tokenizers, HuggingFace Datasets.
* **Orchestration:** LangChain, LangGraph.
* **Real-time Voice AI:** LiveKit, WebRTC.
* **Optimization:** DSPy.
* **Monitoring:** TensorBoard.
* **Vector Stores:** ChromaDB / FAISS.
* **Models:** OpenAI (GPT-4o), Groq (Llama-3), Anthropic (Claude 3.5).

## 🏃‍♂️ Getting Started

1. **Clone the repository:**

```bash
git clone https://github.com/ahmedAEAID/AI-Engineering-Lab.git
cd AI-Engineering-Lab
```

2. **Install dependencies:**

```bash
pip install -r requirements.txt
```

3. **Set up environment variables:**
Rename `.env.example` to `.env` and add your API keys:

```bash
OPENAI_API_KEY=sk-...
GROQ_API_KEY=gsk_...
TAVILY_API_KEY=tvly-...
```

---

*Built with ❤️ by [Ahmed Abd Elkader](https://github.com/ahmedAEAID)*
