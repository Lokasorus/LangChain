from dotenv import load_dotenv
from langchain_openai import ChatGoogleGenerativeAI

load_dotenv()  # Load environment variables from .env file

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature = 0.7, max_completion_token = 150)

result = model.invoke("What is the capital of France?")

print(result.content)
