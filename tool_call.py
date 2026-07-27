from openai import OpenAI
import os
import json
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1"
)
model = os.getenv("GROQ_MODEL") or os.getenv("OPENROUTER_MODEL")

def calculator(a, b, operation):
    if operation == "add":
        return a + b
    elif operation == "subtract":
        return a - b
    elif operation == "multiply":
        return a * b
    elif operation == "divide":
        return a / b

def word_count(text):
    return len(text)

tools = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Perform mathematical calculations.",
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
                "properties": {
                    "text": {
                        "type": "string"
                    }
                },
                "required": ["text"]
            }
        }
    },
]

messages = [
    {
        "role": "system",
        "content": "You are a helpful assistant."
    }
]

while True:

    user = input("enter: ")

    if user.lower() == "404":
        break

    messages.append({
        "role": "user",
        "content": user
    })

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        tools=tools,
        max_tokens=400
    )

    message = response.choices[0].message

    # Always save the assistant's reply to history
    messages.append(message)

    if message.tool_calls:
        # The AI wants to use one or more tools
        for tool_call in message.tool_calls:

            function_name = tool_call.function.name
            arguments = json.loads(tool_call.function.arguments)

            if function_name == "calculator":
                result = calculator(
                    arguments["a"],
                    arguments["b"],
                    arguments["operation"]
                )

            elif function_name == "word_count":
                result = word_count(
                    arguments["text"]
                )

            # Tell the AI what the tool returned
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": str(result)
            })

        # Ask the AI to turn the tool result into a normal reply
        followup = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=tools,
            max_tokens=400
        )
        final_message = followup.choices[0].message
        messages.append(final_message)
        print(final_message.content or "")

    else:
        print(message.content or "")