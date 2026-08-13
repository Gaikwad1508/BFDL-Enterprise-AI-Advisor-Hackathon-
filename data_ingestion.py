import os
import re
import base64
import warnings
import time
import fitz  # PyMuPDF
from dotenv import load_dotenv

warnings.filterwarnings("ignore", category=DeprecationWarning)

from langchain_community.document_loaders import CSVLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from groq import Groq

# Load environment variables
load_dotenv()

def encode_image_to_base64(image_bytes):
    """Encodes raw image bytes to a base64 string for the API."""
    return base64.b64encode(image_bytes).decode('utf-8')

def clean_llm_output(text):
    """Aggressively strips <think> tags and cleans reasoning monologues."""
    cleaned = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
    cleaned = re.sub(r'<think>.*', '', cleaned, flags=re.DOTALL)
    return cleaned.strip()

def describe_image_with_groq(image_bytes, active_api_key):
    """
    Universal OCR & Vision Prompt utilizing the dynamically passed API key.
    """
    client = Groq(api_key=active_api_key)
    base64_image = encode_image_to_base64(image_bytes)
    
    prompt = """
    You are an expert Document Data Extractor. 
    Analyze this page image and extract all useful information into structured Markdown.
    
    1. TEXT: Transcribe all important paragraphs, headings, and context naturally.
    2. TABLES: If you see a grid or financial table, transcribe it perfectly row-by-row into a Markdown table.
    3. CHARTS: If you see a chart, extract the core data points into a bulleted list.
    
    Do not output internal thoughts. Just provide the cleanly formatted Markdown transcription of the page.
    If the page is completely blank, output: BLANK_PAGE
    """

    try:
        response = client.chat.completions.create(
            model="qwen/qwen3.6-27b",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}}
                    ]
                }
            ],
            temperature=0.1,
            max_tokens=2500
        )
        
        return clean_llm_output(response.choices[0].message.content)
        
    except Exception as e:
        error_msg = str(e).lower()
        # Trigger rotation for BOTH rate limits (429) and invalid keys (401)
        if "429" in error_msg or "rate limit" in error_msg or "401" in error_msg or "invalid api key" in error_msg:
            raise BaseException("ROTATE_KEY")
        
        print(f"[WARNING] Vision API call failed: {e}")
        return None

def ingest_and_store_data(file_path):
    print(f"[SYSTEM] Initializing Universal Multi-Modal Ingestion for: {file_path}...")
    documents = []
    
    # --- API KEY ROTATION SETUP ---
    keys_env = os.environ.get("GROQ_API_KEY_POOL", "")
    api_keys = [k.strip() for k in keys_env.split(",") if k.strip()]
    
    # Fallback if the user is still using the old single key format
    if not api_keys:
        api_keys = [os.environ.get("GROQ_API_KEY", "").strip()]
        
    current_key_idx = 0
    vision_api_active = len(api_keys) > 0 and bool(api_keys[0])
    # ------------------------------
    
    if file_path.endswith('.csv'):
        loader = CSVLoader(file_path)
        documents = loader.load()
        
    elif file_path.endswith('.pdf'):
        doc = fitz.open(file_path)
        
        for page_num in range(len(doc)):
            page = doc[page_num]
            print(f"\n[SYSTEM] --- Processing Page {page_num + 1} / {len(doc)} ---")
            
            # 1. ATTEMPT PYMUPDF DIGITAL TEXT EXTRACTION
            raw_text = page.get_text("text").strip()
            page_content = f"--- PAGE {page_num + 1} DIGITAL TEXT ---\n{raw_text}\n" if raw_text else ""
            
            # 2. TRIGGER VISION AI
            drawings = page.get_drawings()
            is_scanned = len(raw_text) < 50 
            
            if vision_api_active and (len(drawings) >= 5 or is_scanned):
                pix = page.get_pixmap(dpi=120)
                image_bytes = pix.tobytes("jpeg")
                print(f"[SYSTEM] Analyzing Page {page_num + 1} with Vision AI (Key #{current_key_idx + 1})...")
                
                vision_success = False
                # Retry loop for API Key Rotation
                while not vision_success and vision_api_active:
                    try:
                        analysis = describe_image_with_groq(image_bytes, api_keys[current_key_idx])
                        if analysis and "BLANK_PAGE" not in analysis:
                            page_content += f"\n--- PAGE {page_num + 1} VISUAL/OCR DATA ---\n{analysis}\n"
                            print(f"[SYSTEM] Successfully extracted data from Page {page_num + 1}.")
                        vision_success = True  # Break the retry loop
                        
                    except BaseException as e:
                        if str(e) == "ROTATE_KEY":
                            if current_key_idx < len(api_keys) - 1:
                                current_key_idx += 1
                                print(f"[WARNING] 🚨 API Key Error/Rate Limit! Rotating to API Key #{current_key_idx + 1} and retrying...")
                                time.sleep(1) # Brief pause before retrying
                            else:
                                print("[WARNING] 🚨 All API Keys exhausted or invalid! Disabling Vision API for remaining pages...")
                                vision_api_active = False
                        else:
                            print(f"[WARNING] Skipping visual extraction on page {page_num + 1}. Error: {e}")
                            vision_success = True # Break loop on unknown non-auth errors

            # 3. MERGE AND SAVE
            if page_content.strip():
                doc_meta = Document(
                    page_content=page_content.strip(),
                    metadata={"source": file_path, "page": page_num + 1}
                )
                documents.append(doc_meta)

        print(f"\n[SYSTEM] Successfully parsed and saved data from {len(documents)} pages.")

    else:
        raise ValueError("Unsupported format.")
    
    if not documents:
        raise ValueError("Document is empty or unreadable.")
    
    print("[SYSTEM] Chunking unified page data...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=250)
    chunks = text_splitter.split_documents(documents)
    
    print("[SYSTEM] Generating embeddings...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local("faiss_index")
    
    print(f"[SYSTEM] Successfully indexed {len(chunks)} total chunks into FAISS!")
    return len(chunks)

def search_factsheet(query, k=3):
    """
    Searches the FAISS vector index for the top 'k' most relevant chunks.
    Called dynamically by app.py when answering mutual fund queries.
    """
    try:
        if not os.path.exists("faiss_index"):
            return "No factsheet indexed yet. Please ensure the mutual fund factsheet has been uploaded and processed."

        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
        docs = db.similarity_search(query, k=k)
        
        context_text = "\n\n".join([doc.page_content for doc in docs])
        return context_text
        
    except Exception as e:
        print(f"[ERROR] Vector search failed: {e}")
        return "No relevant factsheet context found."

if __name__ == "__main__":
    # Ensure a local PDF exists for testing when run directly
    if os.path.exists("Factsheet_July-2026.pdf"):
        ingest_and_store_data("Factsheet_July-2026.pdf")
    else:
        print("[ERROR] Factsheet_July-2026.pdf not found in the root directory.")