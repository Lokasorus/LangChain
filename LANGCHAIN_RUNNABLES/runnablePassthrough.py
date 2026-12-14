from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv   
from langchain_groq import ChatGroq   

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0.7, max_output_tokens=500)
model2 = ChatGroq(model="openai/gpt-oss-120b")

from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableSequence, RunnableParallel

prompt1 = PromptTemplate(
    template='Generate a joke about the following topic. \n {topic}',
    input_variables=['topic']
)
prompt2 = PromptTemplate(
    template='Explain the following joke in simple terms. \n {joke}',
    input_variables=['joke']
)

parser = StrOutputParser()

joke_gen_chain = RunnableSequence(prompt1, model, parser)
parallel_chain = RunnableParallel({
    'joke': RunnablePassthrough(),
    'explanation': RunnableSequence(prompt2, model2, parser),
})

final_chain = RunnableSequence(joke_gen_chain, parallel_chain)

print(final_chain.invoke({'topic':'AI'}))