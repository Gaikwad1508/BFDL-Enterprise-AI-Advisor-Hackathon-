import streamlit as st
import os
import time
import tempfile
from groq import Groq
from audio_recorder_streamlit import audio_recorder
from dotenv import load_dotenv
from data_ingestion import search_factsheet

# Import your backend engines
from agent_core import HackathonAgent
# Assuming you have an ingest function and a search function in your data_ingestion.py
# from data_ingestion import get_relevant_context 

load_dotenv()

# --- Page Configuration ---
st.set_page_config(page_title="BFDL Intelligent Advisor", layout="wide")

# --- Initialize Session State ---
if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": "Welcome to Bajaj FinServ. How can I assist you with your loan account or mutual funds today?"}]
if "agent" not in st.session_state:
    st.session_state.agent = HackathonAgent()
if "telemetry" not in st.session_state:
    st.session_state.telemetry = None
if "mobile_no" not in st.session_state:
    st.session_state.mobile_no = ""
if "groq_client" not in st.session_state:
    st.session_state.groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

# --- SIDEBAR: Login & Observability ---
with st.sidebar:
    st.title("🔐 Customer Login")
    mobile_input = st.text_input("Enter Mobile Number (e.g., 9625095466)", value=st.session_state.mobile_no)
    if st.button("Login"):
        st.session_state.mobile_no = mobile_input
        st.success("Authenticated Successfully.")
    
    st.divider()
    
    st.title("📊 System Observability")
    if st.session_state.telemetry:
        tel = st.session_state.telemetry
        st.metric(label="Response Latency", value=f"{tel.get('latency_ms', 0)} ms")
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric(label="Prompt Tokens", value=tel.get('prompt_tokens', 0))
        with col2:
            st.metric(label="Total Tokens", value=tel.get('total_tokens', 0))
            
        st.metric(label="Est. Cost (USD)", value=f"${tel.get('estimated_cost_usd', 0)}")
        
        status = "Eligible" if tel.get('is_good_customer') else "Standard"
        color = "green" if status == "Eligible" else "gray"
        st.markdown(f"**Cross-Sell Status:** :{color}[{status}]")
    else:
        st.info("Metrics will populate after the first query.")

# --- MAIN UI: Chat & Voice Interface ---
st.title("💬 BFDL Intelligent Advisor")

# Display Chat History
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# User Input (Text or Voice)
user_query = None

# 1. Voice Input
col1, col2 = st.columns([1, 10])
with col1:
    audio_bytes = audio_recorder(text="", icon_size="2x", icon_name="microphone")

if audio_bytes:
    # Process audio with Groq Whisper
    with st.spinner("Transcribing audio..."):
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as fp:
                fp.write(audio_bytes)
                tmp_path = fp.name
            
            with open(tmp_path, "rb") as file:
                transcription = st.session_state.groq_client.audio.transcriptions.create(
                  file=(tmp_path, file.read()),
                  model="whisper-large-v3",
                  response_format="text"
                )
            user_query = transcription
            os.remove(tmp_path)
        except Exception as e:
            st.error(f"Audio Transcription Failed: {e}")

# 2. Text Input
text_query = st.chat_input("Type your question here...")
if text_query:
    user_query = text_query

# --- AGENT EXECUTION ---
if user_query:
    # Append user query to UI
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        with st.spinner("Analyzing profile & factsheet..."):
            
            # --- RAG RETRIEVAL ---
            # 1. Rewrite follow-up queries using chat memory
            search_query = st.session_state.agent.rewrite_query(user_query, st.session_state.messages)

            # 2. Perform FAISS similarity search on the Mutual Fund Factsheet
            context_chunks = search_factsheet(search_query) 
            
            # --- GENERATION ---
            response_text, telemetry = st.session_state.agent.generate_response(
                user_query=user_query,
                business_context=context_chunks,
                chat_history=st.session_state.messages,
                mobile_no=st.session_state.mobile_no
            )
            
            st.markdown(response_text)
            
            # --- AUDIT TRAIL ---
            with st.expander("🔍 View Context & Audit Trail"):
                st.write("**Retrieved Factsheet Data:**")
                st.info(context_chunks)
                
            # Update State
            st.session_state.telemetry = telemetry
            st.session_state.messages.append({"role": "assistant", "content": response_text})
            st.rerun() # Refresh UI to update sidebar metrics