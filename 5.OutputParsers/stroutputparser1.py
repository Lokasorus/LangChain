from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
import os
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate

from langchain_core.output_parsers import StrOutputParser

os.environ["HF_HOME"] = "F:/PGM/GenAI/LANGCHAIN_MODELS/.cache/huggingface"

llm = HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
  
)
model = ChatHuggingFace(llm=llm)

# 1st prompt -> detailed report

template1 = PromptTemplate(
    template='Write a report on {topic}',
    input_variables=['topic']
)

#2 2nd prompt - Summary

template2 = PromptTemplate(
    template='Write a 5 line summary for the following text. \n {text}',
    input_variables=['text']
)

parser = StrOutputParser()

chain = template1 | model | parser | template2 | model | parser

resultchain = chain.invoke({'topic': 'black hole'})
print(resultchain)