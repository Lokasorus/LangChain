from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()  # Load environment variables from .env file

model = ChatOpenAI(model="gpt-6.1-terra", temperature = 0.7, max_completion_token = 150)

result = model.invoke("What is the capital of France?")

print(result.content)

