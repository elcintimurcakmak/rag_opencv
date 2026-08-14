# RAG Chatbot: OpenCV AI Assistant

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://rag-opencv.streamlit.app)

A Retrieval-Augmented Generation (RAG) chatbot that answers questions about OpenCV using a dedicated knowledge base and a Large Language Model (LLM).

The application retrieves relevant information from an OpenCV knowledge base and uses the retrieved context to generate accurate and context-aware answers. The chatbot is implemented using Python, LlamaIndex, and Streamlit.

---

## Features

* **Retrieval-Augmented Generation (RAG):** Combines vector retrieval with generative LLM responses.
* **OpenCV-Specific Knowledge Base:** Grounds answers in dedicated OpenCV documentation.
* **Semantic Document Retrieval:** Finds contextually relevant information using embedding models.
* **LLM-Powered Question Answering:** Generates clear, human-like answers based on retrieved context.
* **Interactive Streamlit Interface:** User-friendly chat interface for seamless interaction.
* **Modular Project Structure:** Clean separation of concerns across loader, engine, and configuration files.
* **Environment-Based Configuration:** Secure handling of API keys via environment variables.
* **Cloud Ready:** Optimized for Streamlit Community Cloud deployment.

---

## Project Architecture

```text
rag_opencv/
│
├── app.py
├── main.py
├── data/
│   └── OpenCV.txt
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── engine.py
│   └── model_loader.py
├── sources.md
├── requirements.txt
├── environment.yml
├── opencv.png
├── .gitignore
└── README.md