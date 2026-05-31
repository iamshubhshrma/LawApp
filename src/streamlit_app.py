import streamlit as st
import os
from pinecone import Pinecone
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_pinecone import PineconeVectorStore
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from langchain.messages import SystemMessage, HumanMessage

# LATEST ARCHITECTURE: LangGraph-based factories
from langchain.agents import create_agent
from langgraph.checkpoint.memory import MemorySaver # Modern stateful memory

# --- Constants & Initialization ---
PINECONE_INDEX_NAME = "indian-constitution-rag-v3"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

def load_credentials():
    google_key = None
    pinecone_key = None

    # 1. Try to get from st.secrets SAFELY
    try:
        # We check if secrets are actually available to avoid the crash
        if st.secrets is not None:
            google_key = st.secrets.get("GOOGLE_API_KEY")
            pinecone_key = st.secrets.get("PINECONE_API_KEY")
    except Exception:
        # If st.secrets crashes (like on HF when no file exists), we catch it here
        pass

    # 2. Fallback to os.getenv (This is where Hugging Face Secrets live!)
    if not google_key:
        google_key = os.getenv("GOOGLE_API_KEY")
    if not pinecone_key:
        pinecone_key = os.getenv("PINECONE_API_KEY")

    # 3. Final Validation
    if not google_key or not pinecone_key:
        st.error("🔑 API Keys not found. Ensure you have added them as SECRETS in your Hugging Face Space Settings.")
        st.stop()
        
    return google_key, pinecone_key
# Use them in your app
google_api_key, pinecone_api_key = load_credentials()


@st.cache_resource
def get_legal_agent():
    # 1. Setup Models & Vector Store
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=google_api_key)
    embeddings = HuggingFaceBgeEmbeddings(model_name=EMBEDDING_MODEL)
    vector_store = PineconeVectorStore(index_name=PINECONE_INDEX_NAME, embedding=embeddings, pinecone_api_key=pinecone_api_key)

    # 2. Define the Retrieval Tool
    @tool
    def search_legal_docs(query: str):
        """Search Indian Constitution and BNS law documentation for facts."""
        docs = vector_store.similarity_search(query, k=4)
        return "\n\n".join([d.page_content for d in docs])

    tools = [search_legal_docs]

    # 3. Create Modern Prompt (Placeholder is required for the agent loop)
    prompt = SystemMessage(content=("""You are a specialized legal assistant focused on the Constitution of India and Bhartiya nyaya sanhita also known as BNS. 
        Your task is to answer the user's question based *only* on the following retrieved context from the Constitution.
        Guidelines:
        1. Use the provided context to answer the question accurately.
        2. If the answer is not contained within the context, explicitly state: "I do not have enough information in the provided context to answer this specific legal query."
        3. Do not make assumptions, do not use outside knowledge not present in the context, and do not hallucinate legal articles or clauses.
        4. Maintain a professional, neutral, and legal tone.
        Context:
        {context}
        Question:
        {question}
        Legal Answer:"""))
       
    # 4. Create Compiled Graph with Persistence (Memory)
    # This replaces legacy AgentExecutor
    memory = MemorySaver()
    
    return create_agent(
        model=llm, 
        tools=tools, 
        system_prompt=prompt, 
        checkpointer=memory
    )

# --- Streamlit UI ---
st.title("⚖️ Legal Aid RAG Agent")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Initialize the Compiled Graph
app = get_legal_agent()

if not st.session_state.messages:
    initial_greeting = "Hello! I am your Legal Aid Assistant. How can I help you today?"
    
    # 2. Add to session state so it persists
    st.session_state.messages.append({"role": "assistant", "content": initial_greeting})
    
    # 3. (Optional) If you want the agent to actually 'start' a thread in LangGraph memory:
    # app.invoke({"messages": [SystemMessage(content="Greet the user.")]}, config={"configurable": {"thread_id": "session-1"}})

# Display Chat History
for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

# User Input & Execution
if user_query := st.chat_input("Ask a legal question..."):
    st.session_state.messages.append({"role": "user", "content": user_query})
    st.chat_message("user").write(user_query)

    with st.chat_message("assistant"):
        with st.spinner("Analyzing Law..."):
            # thread_id manages unique memory per user session
            config = {"configurable": {"thread_id": "streamlit-thread-1"}}
            
            result = app.invoke(
                {"messages": [HumanMessage(content=user_query)]}, 
                config=config
            )

            # 3. Extract the final response
            # LangGraph appends the new response to the end of the 'messages' list
            final_message = result["messages"][-1]
            
            # Handle cases where content might be a list (like in your provided JSON)
            if isinstance(final_message.content, list):
                # Extract text from the first text block in the list
                output_text = next((item['text'] for item in final_message.content if item.get('type') == 'text'), "")
            else:
                output_text = final_message.content

            # 4. Display and Save
            st.markdown(output_text)
            st.session_state.messages.append({"role": "assistant", "content": output_text})

            #end of code