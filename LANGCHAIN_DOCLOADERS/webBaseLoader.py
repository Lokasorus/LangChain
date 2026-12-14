from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv   
from langchain_groq import ChatGroq  



load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0.7, max_output_tokens=500)
model2 = ChatGroq(model="openai/gpt-oss-120b")

from langchain_community.document_loaders import WebBaseLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

url = 'https://iism26.iitkgp.ac.in/schedule'
loader = WebBaseLoader([url])
docs = loader.load()
    
parser = StrOutputParser()

prompt = PromptTemplate(
    template ='Answer the following question \n {question} from the following text: \n {text}',
    input_variables=['question', 'text']
)





chain = prompt | model | parser
print(chain.invoke({'question':'What is the schedule of the badminton tournament?', 'text': docs[0].page_content}))