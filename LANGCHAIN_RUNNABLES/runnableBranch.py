from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv   
from langchain_groq import ChatGroq   

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0.7, max_output_tokens=500)
model2 = ChatGroq(model="openai/gpt-oss-120b")

from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableBranch, RunnableSequence, RunnableParallel, RunnablePassthrough, RunnableLambda


load_dotenv()

prompt1 = PromptTemplate(
    template ='Write a detailed article on {topic}',
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template ='Write a short summary about the following text. \n {text}',
    input_variables=['text']
)

parser = StrOutputParser()

report_gen_chain = RunnableSequence(prompt1, model, parser)

branch_chain = RunnableBranch(
    (lambda x: len(x.split()) > 100, RunnableSequence(prompt2, model2, parser)),
    RunnablePassthrough()
)

final_chain = RunnableSequence(report_gen_chain, branch_chain)

print(final_chain.invoke({'topic':'Russia vs Ukraine war'}))

