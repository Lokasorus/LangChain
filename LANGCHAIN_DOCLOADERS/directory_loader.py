from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv   
from langchain_groq import ChatGroq  



load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0.7, max_output_tokens=500)
model2 = ChatGroq(model="openai/gpt-oss-120b")

from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from pathlib import Path

loader = DirectoryLoader(
    path=str(Path(__file__).resolve().parent / "books"),
    glob ='*.pdf',
    loader_cls = PyPDFLoader
)

docs = loader.lazy_load()



for(document) in docs:
    print(document.metadata)