from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv   
from langchain_groq import ChatGroq   

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0.7, max_output_tokens=500)
model2 = ChatGroq(model="openai/gpt-oss-120b")

from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnableSequence, RunnableParallel, RunnablePassthrough

def word_counter(text):
    return len(text.split())




propmpt1 = PromptTemplate(
    template='Generate a joke about the following topic. \n {topic}',
    input_variables=['topic']
)

parser = StrOutputParser()

joke_gen_chain = RunnableSequence(propmpt1, model, parser)

parallel_chain = RunnableParallel({
    'joke': RunnablePassthrough(),
    'word_count': RunnableLambda(word_counter),

})

#parallel_chain = RunnableParallel({
    #'joke': RunnablePassthrough(),
    #'word_count': RunnableLambda(lambda x: len(x.split())),

#})

final_chain = RunnableSequence(joke_gen_chain, parallel_chain)

result = final_chain.invoke({'topic':'AI'})

final_result = """{} \n word count - {}""".format(result['joke'], result['word_count'])

print(final_result)
