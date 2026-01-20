# 🧪 AI Engineering Lab

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep_Learning-red?logo=pytorch)
![LangChain](https://img.shields.io/badge/LangChain-LLM_Framework-blue)
![LangGraph](https://img.shields.io/badge/LangGraph-Agentic_Workflows-orange)
![DSPy](https://img.shields.io/badge/DSPy-Prompt_Optimization-purple)
![Tiktoken](https://img.shields.io/badge/Tiktoken-BPE_Tokenization-lightgrey)
![License](https://img.shields.io/badge/License-MIT-green)

## 🚀 Overview
**AI Engineering Lab** is a comprehensive portfolio documenting the end-to-end journey of building modern AI systems. It covers the full spectrum from foundational **Deep Learning** and **NLP internals** to advanced **Generative AI** agents.

This repository serves as a practical reference for:
1.  **[Deep Learning (PyTorch)](pytorch-deep-learning/)**: Building Neural Networks and CNNs from scratch using PyTorch.
2.  **[LLM Internals (Tokenization)](llm-tokenization/)**: Building GPT-4 compatible BPE tokenizers from scratch.
3.  **[LLM Engineering (LangChain)](langchain-fundamentals/)**: Orchestrating chains and RAG pipelines with LangChain.
4.  **[Agentic Systems (LangGraph)](langgraph-agents/)**: Building stateful, multi-agent workflows with LangGraph.
5.  **[Prompt Optimization (DSPy)](dspy-optimization/)**: Compiling and optimizing prompts programmatically using DSPy.

## 📂 Project Structure

```text
AI-Engineering-Lab/
├── 🧠 pytorch-deep-learning/   # Neural Networks, Classification, & Computer Vision
│   ├── 01_workflow_fundamentals.ipynb
│   ├── 02_classification_logic.ipynb
│   └── ...
│
├── 🔠 llm-tokenization/        # BPE Tokenizer, GPT-4 Compatibility & Regex Split
│   ├── src/                    # Modular source code (Regex, GPT-4 Logic)
│   ├── tests/                  # Pytest suite with Arabic & Emoji support
│   └── demo.py                 # Live tokenizer usage example
│
├── 🔗 langchain-fundamentals/  # Core LLM chains & Prompt Templates
│   └── 01_chains_and_prompts.ipynb
│
├── 🤖 langgraph-agents/        # Advanced Multi-Agent Systems & State Machines
│   ├── 03_agentic_patterns.ipynb
│   ├── 07_agentic_rag.ipynb
│   └── ...
│
├── 🎯 dspy-optimization/       # Declarative Prompt Optimization & Compilers
│   ├── 06_optimizers.ipynb
│   └── ...
│
├── .env.example                # Template for API keys
├── requirements.txt            # Project dependencies
└── README.md                   # Main documentation