from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file

embedding = OpenAIEmbeddings(model="text-embedding-3-small", dimensions = 32)

documents = [
    "Delhi is the capital of India.",
    "Paris is the capital of France.",
    "Berlin is the capital of Germany.",
]


result = embedding.embed_documents(documents)

print(str(result))