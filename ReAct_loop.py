from openai import OpenAI
from dotenv import load_dotenv
import os, json

load_dotenv()

client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)
model = os.getenv("GROQ_MODEL")

def calculator(a, b, operation):
    return {
        "add": a + b,
        "subtract": a - b,
        "multiply": a * b,
        "divide": a / b
    }[operation]

def word_count(text):
    return len(text.split())

functions = {
    "calculator": calculator,
    "word_count": word_count
}

tools = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Perform a calculation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "number"},
                    "b": {"type": "number"},
                    "operation": {
                        "type": "string",
                        "enum": ["add", "subtract", "multiply", "divide"]
                    }
                },
                "required": ["a", "b", "operation"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "word_count",
            "description": "Count words in text.",
            "parameters": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"]
            }
        }
    }
]

messages = [{"role": "system", "content": "You are a helpful assistant."}]

while True:
    user = input("Enter: ")

    if user == "404":
        break

    messages.append({"role": "user", "content": user})

    # ReAct loop
    while True:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=tools
        )

        message = response.choices[0].message
        messages.append(message)

        if not message.tool_calls:
            print(message.content)
            break

        for call in message.tool_calls:
            name = call.function.name
            args = json.loads(call.function.arguments)
            result = functions[name](**args)

            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": str(result)
            })