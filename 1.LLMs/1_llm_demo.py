from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()  # Load environment variables from .env file

llm = ChatOpenAI(model="gpt-5.6-terra")

result = llm.invoke("What is the capital of France?")

print(result.text)

