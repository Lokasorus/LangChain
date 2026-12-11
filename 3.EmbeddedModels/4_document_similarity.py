from langchain_openai import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()  # Load environment variables from .env file

embedding = OpenAIEmbeddings(model="text-embedding-3-large", dimensions = 300)
embedding2 = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
documents =[
    "Sachin Tendulkar was the first cricketer to score 100 international centuries.",
    "Virat Kohli scored his 50th ODI century during the 2023 World Cup semifinal against New Zealand.",
    "MS Dhoni sealed India’s victory in the 2011 World Cup final with a six.",
    "Mithali Raj captained India to the Women’s World Cup finals in 2005 and 2017.",
    "Shane Warne famously bowled Mike Gatting with the “Ball of the Century” in the 1993 Ashes."
]

query = "tell me about tendulkar"

doc_embeddings = embedding2.embed_documents(documents)
query_embedding = embedding2.embed_query(query)




scores = cosine_similarity([query_embedding], doc_embeddings).ravel()

index, score = sorted(list(enumerate(scores)), key=lambda x: x[1])[-1]

print(documents[index])
print("similarity score:", score)
