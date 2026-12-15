import ollama
user_input=input("enter your prompt:")
response=ollama.generate(
    model="llama3.2",
    prompt=user_input,
)
print(response["response"])



