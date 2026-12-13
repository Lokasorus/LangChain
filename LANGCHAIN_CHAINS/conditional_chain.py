from typing import Literal

from dotenv import load_dotenv
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import (
    RunnableBranch,
    RunnableLambda,
    RunnablePassthrough,
)
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    max_output_tokens=500,
)


class Feedback(BaseModel):
    sentiment: Literal["positive", "negative"] = Field(
        description="The sentiment of the feedback"
    )


sentiment_parser = PydanticOutputParser(pydantic_object=Feedback)
reply_parser = StrOutputParser()

classifier_prompt = PromptTemplate(
    template=(
        "Classify this feedback as positive or negative.\n\n"
        "{feedback}\n\n"
        "{format_instructions}"
    ),
    input_variables=["feedback"],
    partial_variables={
        "format_instructions": sentiment_parser.get_format_instructions(),
    },
)

classifier_chain = classifier_prompt | model | sentiment_parser

positive_prompt = PromptTemplate.from_template(
    "Write a brief thank-you reply to this positive feedback:\n{feedback}"
)
negative_prompt = PromptTemplate.from_template(
    "Write a brief, empathetic reply to this negative feedback:\n{feedback}"
)

branch_chain = RunnableBranch(
    (
        lambda data: data["sentiment"] == "positive",
        positive_prompt | model | reply_parser,
    ),
    (
        lambda data: data["sentiment"] == "negative",
        negative_prompt | model | reply_parser,
    ),
    RunnableLambda(lambda _: "Could not determine sentiment."),
)

chain = RunnablePassthrough.assign(
    sentiment=classifier_chain | RunnableLambda(lambda result: result.sentiment)
) | branch_chain

result = chain.invoke({"feedback": "The product is amazing! I love it."})
print(result)

chain.get_graph().print_ascii()