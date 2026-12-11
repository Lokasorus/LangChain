from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
import os
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file

os.environ["HF_HOME"] = "F:/PGM/GenAI/LANGCHAIN_MODELS/.cache/huggingface"

llm = HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
    pipeline_kwargs={"max_new_tokens": 300, "temperature": 0.2}
)
model = ChatHuggingFace(llm=llm)

messages = [
    SystemMessage(content="You are a helpful assistant."),
    HumanMessage(content ="Tell me about Langchauin."),
]

result = model.invoke(messages)

messages.append(AIMessage(content=result.content))

print(result.content)
