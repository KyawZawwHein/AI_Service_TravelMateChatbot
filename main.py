import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from groq import Groq
from dotenv import load_dotenv


from langchain_qdrant import QdrantVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.document_loaders import Docx2txtLoader
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams


load_dotenv()

app = FastAPI(
    title="Travel_mate AI service",
    description="Llama 3.3 Powered Travel Guide API with Qdrant RAG"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))


print("📥 Loading Local Embedding Model (all-MiniLM-L6-v2)...")
embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

QDRANT_URL = "http://127.0.0.1:6333"  
COLLECTION_NAME = "travelmate_knowledge"

client = QdrantClient(url=QDRANT_URL)

try:
    client.get_collection(collection_name=COLLECTION_NAME)
    print(f"✅ Existing Qdrant Collection '{COLLECTION_NAME}' found!")
except Exception:
    print(f"📝 Creating new Qdrant Collection '{COLLECTION_NAME}'...")
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=384, distance=Distance.COSINE),
    )

vector_store = QdrantVectorStore(
    client=client,
    collection_name=COLLECTION_NAME,
    embedding=embedding_model,
)

DOCS_FILE = "./data/Untitled design.docx"

if os.path.exists(DOCS_FILE):

    if len(client.scroll(collection_name=COLLECTION_NAME, limit=1)[0]) == 0:
        print("📖 Reading English Word Document (.docx)...")
        loader = Docx2txtLoader(DOCS_FILE)
        pages = loader.load()
        
        text_splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        docs = text_splitter.split_documents(pages)
        
        print("📥 Injecting Word Docs Knowledge into Qdrant Local Server...")
        vector_store.add_documents(docs)
        print("✅ Word Docs Ingestion complete!")
    else:
        print("ℹ️ Qdrant DB already has data. Skipping ingestion.")
else:
    print(f"⚠️ Warning: {DOCS_FILE} not found. Please put your Word file in data folder.")

class ChatRequest(BaseModel):
    message: str

@app.get("/")
def defaultscreen():
    return {"message": "TravelMate AI RAG Service is online."}

@app.post("/v1/chat")
async def ask_chatbot(chat: ChatRequest):
    try:

        docs = vector_store.similarity_search(chat.message, k=2)
        context = "\n".join([doc.page_content for doc in docs])
        
        print(f"🔍 [Qdrant DB Context Found]:\n{context}\n")

 
        system_content = f"""You are a helpful travel assistant for the Travel Mate app. 
Please reply in clear, natural, and grammatically correct Burmese language (မြန်မာဘာသာ). 
Avoid direct translation from English. Use standard Burmese spoken tone.

အောက်ပါ ပေးထားသော 'Context (ခရီးသွားမှတ်စုအချက်အလက်)' ကို အခြေခံ၍ အသုံးပြုသူ၏ မေးခွန်းကို တိကျစွာ ဖြေကြားပေးပါ။

Context:
{context}
"""

      
        completion = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system_content},
                {"role": "user", "content": chat.message}
            ],
            temperature=0.3
        )
        
        AI_reply = completion.choices[0].message.content
        return {"reply": AI_reply}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"AI Engine Error: {str(e)}")