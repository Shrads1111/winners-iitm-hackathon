import os, warnings, logging, sys, io
import pandas as pd
from flask import Flask, request, jsonify
from flask_cors import CORS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import google.generativeai as genai
from google.api_core.exceptions import ResourceExhausted
from dotenv import load_dotenv

# --- 1. LOAD .env FILE & SUPPRESS WARNINGS ---
load_dotenv() # Load variables from .env file

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["LLAMA_CPP_LOG_LEVEL"] = "ERROR"
warnings.filterwarnings("ignore")
logging.getLogger("llama_cpp").setLevel(logging.ERROR)
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
print("✅ Clean startup — warnings suppressed.")

# --- 2. CONFIG & GLOBAL PATHS (Loaded from .env) ---
DATA_FILE = 'GPT_input_DB.xlsx' # Path to your Excel DB
INDEX_PATH = os.getenv("FAISS_INDEX_PATH", "faiss_index")
MODEL_PATH = os.getenv("LLAMA_MODEL_PATH", "models/Meta-Llama-3-8B-Instruct-Q6_K.gguf")
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "multi-qa-MiniLM-L6-cos-v1")
N_GPU_LAYERS = int(os.getenv("N_GPU_LAYERS", -1))
TEMPERATURE = float(os.getenv("TEMPERATURE", 0.5))
MAX_TOKENS = int(os.getenv("MAX_TOKENS", 700))

# --- 3. INITIALIZE VECTOR STORE (Run once at startup) ---
vectorstore = None
embedding_function = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)

try:
    if os.path.exists(INDEX_PATH):
        vectorstore = FAISS.load_local(
            INDEX_PATH, 
            embedding_function,
            allow_dangerous_deserialization=True 
        )
        print(f"✅ Loaded existing FAISS index from '{INDEX_PATH}'.")
    else:
        print(f"No index found at '{INDEX_PATH}'. Building new index...")
        df = pd.read_excel(DATA_FILE, engine="openpyxl")
        texts = [" | ".join([str(x) for x in row if pd.notnull(x)]) for _, row in df.iterrows()]
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50, length_function=len)
        documents = text_splitter.create_documents(texts)
        vectorstore = FAISS.from_documents(documents, embedding_function)
        vectorstore.save_local(INDEX_PATH)
        print(f"✅ New FAISS index built and saved to '{INDEX_PATH}'.")
        
except FileNotFoundError:
    print(f"❌ FATAL ERROR: Database file not found at '{DATA_FILE}'. Server cannot start.")
except Exception as e:
    print(f"❌ FATAL ERROR: Failed to load or build vector store: {e}")
    
# --- 4. LOAD BOTH MODELS (Run once at startup) ---
llm_local = None
llm_gemini = None

# Try to load Local Llama-3
try:
    from llama_cpp import Llama
    stdout_backup = sys.stdout
    sys.stdout = io.StringIO()
    llm_local = Llama(
        model_path=MODEL_PATH,
        n_gpu_layers=N_GPU_LAYERS,
        verbose=False,
        n_ctx=4096
    )
    sys.stdout = stdout_backup
    print(f"✅ Local Llama Model loaded: {MODEL_PATH}")
except ImportError:
     print("⚠️  llama_cpp not installed. Local model is unavailable.")
except Exception as e:
     print(f"⚠️  Local LLM '{MODEL_PATH}' failed to load: {e}")

# Try to load Gemini API
try:
    API_KEY = os.getenv('GOOGLE_GENAI_API_KEY')
    if not API_KEY:
        print("⚠️  'GOOGLE_GENAI_API_KEY' environment variable not set. Gemini is unavailable.")
    else:
        genai.configure(api_key=API_KEY)
        llm_gemini = genai.GenerativeModel("gemini-2.5-flash")
        # Test call to check if key is valid
        llm_gemini.generate_content("test", generation_config=genai.types.GenerationConfig(max_output_tokens=5))
        print("✅ Gemini API (gemini-1.5-flash) configured and ready.")
except Exception as e:
    print(f"⚠️  Failed to configure Gemini API: {e}. Gemini is unavailable.")

# --- 5. INITIALIZE FLASK APP ---
app = Flask(__name__)
CORS(app)

# --- 6. DEFINE FLASK API ROUTE ---
@app.route('/recommendation', methods=['POST'])
def get_recommendation():
    if vectorstore is None:
        return jsonify({'error': 'Server is not ready. Vector store failed to load.'}), 503

    user_prompt = request.json.get('prompt', '')
    if not user_prompt:
        return jsonify({'error': 'No prompt provided in the request body.'}), 400

    # Get model choice from request, default to 'gemini'
    model_choice = request.json.get('model_to_use', 'gemini').lower()
    
    print(f"\nProcessing query: '{user_prompt}' using '{model_choice}' model.")

    try:
        # 1. Retrieve context
        docs = vectorstore.similarity_search(user_prompt, k=3)
        context = "\n".join([d.page_content for d in docs])
        retrieved_docs_content = [d.page_content for d in docs]

        # 2. Build the prompt
        prompt_template = f"""
You are a road safety expert.
Use the following context from the database to answer the question in detail.

Context:
{context}

Question: {user_prompt}

Answer:
"""
        response_text = ""
        model_used = model_choice

        # 3. Generate response based on dynamic choice
        if model_choice == 'local':
            if llm_local is None:
                print("❌ Error: 'local' model requested but it failed to load at startup.")
                return jsonify({'error': 'Local model is unavailable. Check server logs.'}), 503
                
            print("Generating response with Local Llama...")
            output = llm_local(
                prompt=prompt_template, 
                max_tokens=MAX_TOKENS, 
                temperature=TEMPERATURE,
                stop=["Question:", "\n\n"]
            )
            response_text = output["choices"][0]["text"].strip()

        elif model_choice == 'gemini':
            if llm_gemini is None:
                print("❌ Error: 'gemini' model requested but it failed to load at startup.")
                return jsonify({'error': 'Gemini API is unavailable. Check server logs.'}), 503

            print("Generating response with Gemini API...")
            try:
                # Pass temperature and max_tokens to Gemini as well
                config = genai.types.GenerationConfig(
                    max_output_tokens=MAX_TOKENS,
                    temperature=TEMPERATURE
                )
                response = llm_gemini.generate_content(prompt_template, generation_config=config)
                response_text = response.text.strip()
            except ResourceExhausted as e:
                print(f"❌ Gemini API Error (429 Quota Exceeded): {e}")
                response_text = "Gemini explanation failed due to a 429 quota error. Please wait a minute and retry."
            except Exception as e:
                print(f"❌ Gemini API Error: {e}")
                response_text = f"Gemini explanation failed due to an unexpected API error: {e}"
        else:
            print(f"❌ Error: Invalid model choice '{model_choice}'.")
            return jsonify({'error': f"Invalid 'model_to_use'. Choose 'local' or 'gemini'."}), 400

        print("✅ RAG process successful.")

        # 4. Return the new JSON response
        return jsonify({
            'model_used': model_used,
            'llm_explanation': response_text,
            'retrieved_context': retrieved_docs_content
        })

    except Exception as e:
        print(f"❌ Error during RAG processing: {e}")
        return jsonify({'error': f'An error occurred during processing: {str(e)}'}), 500

# --- 7. RUN THE FLASK SERVER ---
if __name__ == '__main__':
    app.run(debug=False, host='127.0.0.1', port=5000)

