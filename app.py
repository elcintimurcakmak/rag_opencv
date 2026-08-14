import streamlit as st

st.set_page_config(page_title="OpenCV Chatbot", page_icon="🤖", layout="centered")

col1, col2, col3 = st.columns([3, 5, 3])
with col1:
    st.image("opencv.png", width=200)

with col2:
    st.title("AI Assistant", text_alignment= "center")

with col3:
    st.write("")
    if st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

st.divider()

@st.cache_resource
def load_engine():
    with st.spinner("Please wait..."):
        from src.engine import get_chat_engine
        from src.model_loader import initialise_llm, get_embedding_model
        
        llm = initialise_llm()
        embed_model = get_embedding_model()
        return get_chat_engine(llm=llm, embed_model=embed_model)

chat_engine = load_engine()

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask a question about OpenCV..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents..."):
            response = chat_engine.chat(prompt)
            st.markdown(str(response))
            
    st.session_state.messages.append({"role": "assistant", "content": str(response)})