from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel
load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0.7, max_output_tokens=500)
model2 = ChatGroq(model="openai/gpt-oss-120b")

parser = StrOutputParser()

prompt1 = PromptTemplate(
    template='Generate short and simple notes from the following text. \n {text}',
    input_variables=['text']
)

prompt2 = PromptTemplate(
    template ='Generate 5 short questions answers from the following text. \n {text}',
    input_variables=['text']
)


prompt3 = PromptTemplate(
    template = 'Merge the provided notes and quiz into a single document. \n Notes: {notes} \n Quiz: {quiz}',
    input_variables=['notes', 'quiz']
)

parallel_chain = RunnableParallel({
    'notes': prompt1 | model | parser,
    'quiz': prompt2 | model2 | parser
})

merge_chain = prompt3 | model | parser

chain = parallel_chain | merge_chain

result = chain.invoke({'text':'The unemployment rate in India has been a persistent issue for decades. Despite various government initiatives and economic reforms, the country continues to face challenges in creating sufficient job opportunities for its growing population. The COVID-19 pandemic further exacerbated the situation, leading to widespread job losses and economic instability. Addressing unemployment requires a multi-faceted approach, including skill development, investment in key sectors, and fostering entrepreneurship to stimulate job creation.'})

print(result)
chain.get_graph().print_ascii()

