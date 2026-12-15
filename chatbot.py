import httpx
import ollama
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

MODEL = "llama3.2"
MAX_MESSAGE_LENGTH = 4000
MAX_HISTORY_MESSAGES = 40


@app.get("/")
def home():
    return render_template(
        "index.html",
        model=MODEL,
        max_message_length=MAX_MESSAGE_LENGTH,
    )


@app.post("/api/chat")
def chat():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error="Send a valid JSON request."), 400

    message = payload.get("message")
    if not isinstance(message, str):
        return jsonify(error="Write a message before sending."), 400

    message = message.strip()
    if not message:
        return jsonify(error="Write a message before sending."), 400
    if len(message) > MAX_MESSAGE_LENGTH:
        return jsonify(error=f"Messages must be {MAX_MESSAGE_LENGTH} characters or fewer."), 400

    history = payload.get("history", [])
    if not isinstance(history, list) or len(history) > MAX_HISTORY_MESSAGES:
        return jsonify(error="Conversation history is invalid."), 400

    messages = []
    for entry in history:
        if (
            not isinstance(entry, dict)
            or entry.get("role") not in {"user", "assistant"}
            or not isinstance(entry.get("content"), str)
        ):
            return jsonify(error="Conversation history contains an invalid message."), 400
        messages.append({"role": entry["role"], "content": entry["content"]})

    messages.append({"role": "user", "content": message})

    try:
        response = ollama.chat(model=MODEL, messages=messages)
    except (httpx.ConnectError, httpx.ConnectTimeout):
        return jsonify(error="Ollama is running locally? Start Ollama and try again."), 503

    return jsonify(result=response["message"]["content"])


if __name__ == "__main__":
    app.run()
