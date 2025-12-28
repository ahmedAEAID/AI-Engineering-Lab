# 🤖 LangGraph Agents & Workflows

This directory focuses on building **stateful, cyclic, and multi-agent applications** using LangGraph. Unlike traditional linear chains, these workflows support loops, persistence, and complex human-in-the-loop interactions.

## 📚 Notebooks Overview

| # | Module | Description |
|---|---|---|
| **00** | [00_quickstart.ipynb](00_quickstart.ipynb) | Introduction to LangGraph basics: Nodes, Edges, and State. |
| **01** | [01_schemas_basics.ipynb](01_schemas_basics.ipynb) | Defining `TypedDict` and Pydantic schemas for state management. |
| **02** | [02_chatbot_memory.ipynb](02_chatbot_memory.ipynb) | Implementing **Checkpointers** for long-term conversation memory. |
| **03** | [03_agentic_patterns.ipynb](03_agentic_patterns.ipynb) | Building **ReAct** agents and **Plan-and-Execute** architectures. |
| **04** | [04_corrective_rag.ipynb](04_corrective_rag.ipynb) | **Self-Correcting RAG**: Agents that verify retrieval quality and fallback to web search. |
| **05** | [05_streaming_responses.ipynb](05_streaming_responses.ipynb) | Handling token streaming for real-time chat UX. |
| **06** | [06_deployment.ipynb](06_deployment.ipynb) | Preparing the graph for production deployment via API. |
| **07** | [07_agentic_rag.ipynb](07_agentic_rag.ipynb) | Advanced RAG with reasoning capabilities and tool use. |
| **99** | [99_long_term_memory_legacy.ipynb](99_long_term_memory_legacy.ipynb) | *Legacy approach* for summarizing long context. |

## 🔑 Key Concepts
* **State Management:** Passing context seamlessly between graph nodes.
* **Conditional Edges:** Dynamic routing based on LLM decisions (Router).
* **Human-in-the-loop:** Interrupting graph execution for user approval.