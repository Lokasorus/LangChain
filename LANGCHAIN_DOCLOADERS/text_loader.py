from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv   
from langchain_groq import ChatGroq  



load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0.7, max_output_tokens=500)
model2 = ChatGroq(model="openai/gpt-oss-120b")

from langchain_community.document_loaders import TextLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate


loader = TextLoader('F:\PGM\GenAI\LANGCHAIN_MODELS\LANGCHAIN_DOCLOADERS\cricket.txt', encoding='utf-8')

docs = loader.load()

prompt = PromptTemplate(
    template='Summarize the following text: \n {text}',
    input_variables=['text']
)

parser = StrOutputParser()

print(type(docs))

print(len(docs))
print(docs[0])
print(type(docs[0]))
print(docs[0].page_content)
print(docs[0].metadata)

chain = prompt | model | parser
print(chain.invoke({'text': docs[0].page_content}))