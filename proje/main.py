import os
from flask import Flask, render_template, request, Response
from openai import OpenAI
import json

app = Flask(__name__)

client = OpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com"
)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    messages = data.get("messages", [])
    mode = data.get("mode", "think")  # varsayılan "düşün"

    # Sistem talimatı ekleyelim (dosya karmaşasını önler)
    if not any(m["role"] == "system" for m in messages):
        messages.insert(0, {
            "role": "system",
            "content": "Sen kodlama ve yazılım konusunda uzman bir asistansın. "
                       "Cevaplarında kod bloklarını her zaman ``` işaretleriyle ver ve "
                       "açıklamalarını net tut."
        })

    def generate():
        if mode == "think":
            response = client.chat.completions.create(
                model="deepseek-reasoner",
                messages=messages,
                stream=True
            )
            reasoning = ""
            answer_started = False
            for chunk in response:
                delta = chunk.choices[0].delta
                if getattr(delta, "reasoning_content", None):
                    reasoning += delta.reasoning_content
                    yield f"data: {json.dumps({'type': 'thinking', 'content': delta.reasoning_content})}\n\n"
                if delta.content:
                    if not answer_started:
                        yield f"data: {json.dumps({'type': 'thinking_end'})}\n\n"
                        answer_started = True
                    yield f"data: {json.dumps({'type': 'answer', 'content': delta.content})}\n\n"
            yield "data: [DONE]\n\n"

        elif mode == "search":
            response = client.chat.completions.create(
                model="deepseek-chat",
                messages=messages,
                stream=True,
                extra_body={"search": True}
            )
            for chunk in response:
                if chunk.choices[0].delta.content:
                    yield f"data: {json.dumps({'type': 'answer', 'content': chunk.choices[0].delta.content})}\n\n"
            yield "data: [DONE]\n\n"

        else:  # normal (default think olarak ayarlıyorum)
            response = client.chat.completions.create(
                model="deepseek-chat",
                messages=messages,
                stream=True
            )
            for chunk in response:
                if chunk.choices[0].delta.content:
                    yield f"data: {json.dumps({'type': 'answer', 'content': chunk.choices[0].delta.content})}\n\n"
            yield "data: [DONE]\n\n"

    return Response(generate(), mimetype="text/event-stream")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080)
