import os
from dotenv import load_dotenv
from groq import Groq

# Read .env and load its values into environment variables
load_dotenv()

# Create the client. It picks up the key from the environment.
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

response = client.chat.completions.create(
    model="llama-3.1-8b-instant",
    messages=[
        {"role": "system", "content": "You are a concise assistant. Answer in one sentence."},
        {"role": "user",   "content": "What is retrieval augmented generation?"}
    ],
    temperature=0.2,
)

print("ANSWER:")
print(response.choices[0].message.content)

print("\nTOKENS USED:")
print("  input :", response.usage.prompt_tokens)
print("  output:", response.usage.completion_tokens)
print("  total :", response.usage.total_tokens)