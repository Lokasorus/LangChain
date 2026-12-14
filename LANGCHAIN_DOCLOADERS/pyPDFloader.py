from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv   
from langchain_groq import ChatGroq  

#works page by page, make every page a doc object


load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0.7, max_output_tokens=200)
model2 = ChatGroq(model="openai/gpt-oss-120b")

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

loader = PyPDFLoader('F:\PGM\GenAI\LANGCHAIN_MODELS\LANGCHAIN_DOCLOADERS\dl-curriculum.pdf')

docs = loader.load()

print(type(docs))
print(len(docs))
print(docs)
print(docs[0].page_content)




