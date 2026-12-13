from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
import os
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate

from langchain_classic.output_parsers.structured import (
    StructuredOutputParser,
    ResponseSchema,
)

os.environ["HF_HOME"] = "F:/PGM/GenAI/LANGCHAIN_MODELS/.cache/huggingface"

llm = HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
  
)
model = ChatHuggingFace(llm=llm)

schema = [
    ResponseSchema(name="fact_1", description="First fact about the topic"),
    ResponseSchema(name="fact_2", description="Second fact about the topic"),
    ResponseSchema(name="fact_3", description="Third fact about the topic"),
]

parser = StructuredOutputParser.from_response_schemas(schema)

template = PromptTemplate(
    template = 'Give 3 facts about {topic} \n {format_instruction}',
    input_variables = ['topic'],
    partial_variables ={'format_instruction':parser.get_format_instructions()}
)

chain = template | model | parser
result = chain.invoke({'topic':'black hole'})
print(result)

#no data validatiion