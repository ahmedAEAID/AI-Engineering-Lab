# 🧠 DSPy Optimization

This directory explores **DSPy (Declarative Self-improving Python)**, a framework that abstracts away manual prompt engineering. Instead of tweaking strings, we program the LM pipeline and let DSPy **compile** and **optimize** the prompts automatically using metrics.

## 📚 Notebooks Overview

| # | Module | Description |
|---|---|---|
| **01** | [01_introduction.ipynb](01_introduction.ipynb) | Getting started with the DSPy programming model. |
| **02** | [02_multi_model_setup.ipynb](02_multi_model_setup.ipynb) | Configuring different LM backends (OpenAI, Groq, HF). |
| **03** | [03_signatures_basics.ipynb](03_signatures_basics.ipynb) | Defining **Signatures** (Input/Output interfaces) instead of raw prompts. |
| **04** | [04_core_modules.ipynb](04_core_modules.ipynb) | Using `dspy.ChainOfThought`, `dspy.Predict`, and `dspy.ReAct`. |
| **05** | [05_data_and_metrics.ipynb](05_data_and_metrics.ipynb) | Creating training datasets and defining custom evaluation metrics. |
| **06** | [06_optimizers.ipynb](06_optimizers.ipynb) | Using **Teleprompters** (`BootstrapFewShot`, `MIPRO`) to auto-optimize prompts. |
| **07** | [07_rag_optimization.ipynb](07_rag_optimization.ipynb) | Compiling a RAG pipeline to improve retrieval relevance and answer accuracy. |
| **08** | [08_practice_refine.ipynb](08_practice_refine.ipynb) | Iterative refinement and debugging of DSPy programs. |
| **09** | [09_structured_outputs.ipynb](09_structured_outputs.ipynb) | Enforcing JSON schemas and Pydantic validation on outputs. |

## 💡 Why DSPy?
* **Modular:** Swap models without rewriting prompts.
* **Optimizable:** Treat prompts as weights that can be trained.
* **Clean Code:** Pythonic syntax (`class`, `def`) instead of magic strings.