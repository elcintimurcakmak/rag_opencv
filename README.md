OpenCV AI Assistant (RAG Chatbot)
An intelligent Retrieval-Augmented Generation (RAG) conversational AI built to answer questions about OpenCV. The assistant leverages LlamaIndex, Groq LLM, and HuggingFace Embeddings to provide fast, precise, and context-aware responses based on technical documentation and custom datasets.

Key Features
Ultra-Fast Responses: Powered by Groq's high-performance LLM inference engine.
Context-Aware (RAG): Uses LlamaIndex to query custom OpenCV knowledge bases and documents without hallucinations.
Local Embeddings: Utilizes HuggingFace sentence-transformers for effective vector search and document indexing.
Streamlit Web Interface: A clean, intuitive, and interactive chat UI built with Streamlit.
Secure Configuration: API keys and sensitive environment variables are kept safe using .env locally and Streamlit Secrets in production.
Architecture and Tech Stack
Frontend / UI: Streamlit
Orchestration Framework: LlamaIndex
LLM Engine: Groq
Embedding Model: HuggingFace Transformers / Sentence-Transformers
Language: Python 3.11+
Getting Started Locally
Follow these steps to run the application on your local machine:
Prerequisites:
Make sure you have Python installed and git configured on your system.
Clone the Repository:
git clone https://github.com/elcintimurcakmak/chatbot_rag_opencv.git
cd chatbot_rag_opencv
Set Up a Virtual Environment:
python3 -m venv venv
source venv/bin/activate
Install Dependencies:
pip install -r requirements.txt
Configure Environment Variables:
Create a .env file in the root directory and add your Groq API key:
GROQ_API_KEY=your_actual_groq_api_key_here
Run the App:
streamlit run main_streamlit.py
Open http://localhost:8501 in your browser to view the application.

Deployment (Streamlit Community Cloud)
This project is optimized for deployment on Streamlit Cloud:
Push this repository to GitHub.
Sign in to share.streamlit.io.
Create a new app pointing to your repository, set the branch to main, and main file path to main_streamlit.py.
Under Advanced Settings > Secrets, add your API key:
GROQ_API_KEY = "your_actual_groq_api_key_here"
Click Deploy.
Project Structure
src/
├── init.py
├── config.py           # Project settings and system prompts
├── engine.py           # RAG pipeline and Chat Engine logic
└── model_loader.py     # Initialization of LLM and Embedding models
data/                   # Knowledge base documents (.pdf, .txt, etc.)
main_streamlit.py       # Streamlit entry point
requirements.txt        # Python dependencies
README.md               # Project documentation