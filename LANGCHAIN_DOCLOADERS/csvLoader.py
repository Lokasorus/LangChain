from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv   
from langchain_groq import ChatGroq  



load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0.7, max_output_tokens=500)
model2 = ChatGroq(model="openai/gpt-oss-120b")

from langchain_community.document_loaders import CSVLoader

loader = CSVLoader(file_path='F:\PGM\GenAI\LANGCHAIN_MODELS\LANGCHAIN_DOCLOADERS\Social_Network_Ads.csv')

data = loader.load()

print(data)
print(len(data))

#for every row different doc object, each row is a doc object, each column is a metadata field