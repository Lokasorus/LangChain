from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv   
from langchain_groq import ChatGroq   

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0.7, max_output_tokens=500)
model2 = ChatGroq(model="openai/gpt-oss-120b")

from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.output_parsers import StrOutputParser   
from langchain_core.runnables import RunnableParallel, RunnableSequence

prompt1 = PromptTemplate(
    template ='Generate a tweet about the following topic. \n {topic}',
    input_variables=['topic']
)
prompt2 = PromptTemplate(
    template ='Generate a LinkedIn post about the following topic. \n {topic}',
    input_variables=['topic']
)
parser = StrOutputParser()
chain = RunnableParallel({
    'tweet': RunnableSequence(prompt1, model, parser),
    'linkedin': RunnableSequence(prompt2, model2, parser),
})

print(chain.invoke({'topic':'AI'}))