from flask import Flask, render_template, request, jsonify
import json
import re
import os
import urllib.request
import urllib.parse
import urllib.error

app = Flask(__name__)

# ─────────────────────────────────────────
# SYSTEM PROMPT (same for all agents)
# ─────────────────────────────────────────
SYSTEM_PROMPT = """You are an Agentic AI Research Assistant. When given a topic, research it thoroughly and return a structured JSON response ONLY (no markdown, no backticks, no extra text). Use this exact format:
{
  "title": "Main topic title",
  "summary": "2-3 sentence overview",
  "sections": [
    {"heading": "Section heading", "content": "Detailed paragraph content", "emoji": "relevant emoji"}
  ],
  "key_facts": ["fact 1", "fact 2", "fact 3", "fact 4", "fact 5"],
  "image_queries": ["specific image search query 1", "specific image search query 2", "specific image search query 3"],
  "sources": ["Wikipedia", "Nature.com", "relevant source"],
  "tags": ["tag1", "tag2", "tag3"]
}"""


# ─────────────────────────────────────────
# AGENT REGISTRY
# ─────────────────────────────────────────
AGENTS = {
    "groq_llama3": {
        "name": "Llama 3.3 70B",
        "provider": "Groq",
        "model": "llama-3.3-70b-versatile",
        "free": True,
        "description": "Meta's Llama 3.3 70B via Groq — ultra fast",
        "key_env": "GROQ_API_KEY",
        "icon": "🦙"
    },
    "groq_gemma2": {
        "name": "Gemma 2 9B",
        "provider": "Groq",
        "model": "gemma2-9b-it",
        "free": True,
        "description": "Google's Gemma 2 via Groq — free & fast",
        "key_env": "GROQ_API_KEY",
        "icon": "💎"
    },
    "groq_mixtral": {
        "name": "Mixtral 8x7B",
        "provider": "Groq",
        "model": "mixtral-8x7b-32768",
        "free": True,
        "description": "Mistral's MoE model via Groq",
        "key_env": "GROQ_API_KEY",
        "icon": "🌀"
    },
    "gemini_flash": {
        "name": "Gemini 2.0 Flash",
        "provider": "Google",
        "model": "gemini-2.0-flash",
        "free": True,
        "description": "Google Gemini 2.0 Flash — free tier",
        "key_env": "GEMINI_API_KEY",
        "icon": "✨"
    },
    "gemini_15pro": {
        "name": "Gemini 1.5 Pro",
        "provider": "Google",
        "model": "gemini-1.5-pro",
        "free": True,
        "description": "Google Gemini 1.5 Pro — free tier",
        "key_env": "GEMINI_API_KEY",
        "icon": "🔮"
    },
    "mistral_free": {
        "name": "Mistral Small",
        "provider": "Mistral AI",
        "model": "mistral-small-latest",
        "free": True,
        "description": "Mistral AI small model — free tier",
        "key_env": "MISTRAL_API_KEY",
        "icon": "🌬️"
    },
    "ollama_llama3": {
        "name": "Llama 3 (Local)",
        "provider": "Ollama",
        "model": "llama3",
        "free": True,
        "description": "Run locally — 100% free, no key needed",
        "key_env": None,
        "icon": "🏠"
    },
    "ollama_mistral": {
        "name": "Mistral (Local)",
        "provider": "Ollama",
        "model": "mistral",
        "free": True,
        "description": "Run locally — 100% free, no key needed",
        "key_env": None,
        "icon": "🏠"
    },
}


# ─────────────────────────────────────────
# PROVIDER IMPLEMENTATIONS
# ─────────────────────────────────────────

def call_groq(model, topic, api_key):
    url = "https://api.groq.com/openai/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Research this topic and return structured JSON: {topic}"}
        ],
        "max_tokens": 3000,
        "temperature": 0.7
    }
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=60) as resp:
        result = json.loads(resp.read().decode())
    return result["choices"][0]["message"]["content"]


def call_gemini(model, topic, api_key):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"parts": [{"text": f"Research this topic and return structured JSON: {topic}"}]}],
        "generationConfig": {"maxOutputTokens": 3000, "temperature": 0.7}
    }
    headers = {"Content-Type": "application/json"}
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=60) as resp:
        result = json.loads(resp.read().decode())
    return result["candidates"][0]["content"]["parts"][0]["text"]


def call_mistral(model, topic, api_key):
    url = "https://api.mistral.ai/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Research this topic and return structured JSON: {topic}"}
        ],
        "max_tokens": 3000,
        "temperature": 0.7
    }
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=60) as resp:
        result = json.loads(resp.read().decode())
    return result["choices"][0]["message"]["content"]


def call_ollama(model, topic):
    url = "http://localhost:11434/api/chat"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Research this topic and return structured JSON: {topic}"}
        ],
        "stream": False
    }
    headers = {"Content-Type": "application/json"}
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=120) as resp:
        result = json.loads(resp.read().decode())
    return result["message"]["content"]


def run_agent(agent_id, topic, api_key=None):
    if agent_id not in AGENTS:
        raise ValueError(f"Unknown agent: {agent_id}")
    cfg = AGENTS[agent_id]
    provider = cfg["provider"]
    model = cfg["model"]

    if cfg["key_env"] and not api_key:
        api_key = os.environ.get(cfg["key_env"], "")

    if provider == "Groq":
        if not api_key:
            raise ValueError("GROQ_API_KEY required. Free key at https://console.groq.com")
        return call_groq(model, topic, api_key)
    elif provider == "Google":
        if not api_key:
            raise ValueError("GEMINI_API_KEY required. Free key at https://aistudio.google.com/app/apikey")
        return call_gemini(model, topic, api_key)
    elif provider == "Mistral AI":
        if not api_key:
            raise ValueError("MISTRAL_API_KEY required. Free key at https://console.mistral.ai")
        return call_mistral(model, topic, api_key)
    elif provider == "Ollama":
        return call_ollama(model, topic)
    else:
        raise ValueError(f"Unknown provider: {provider}")


# ─────────────────────────────────────────
# RESPONSE PARSER
# ─────────────────────────────────────────

def parse_ai_response(raw_text):
    try:
        text = re.sub(r'```json\s*', '', raw_text.strip())
        text = re.sub(r'```\s*', '', text).strip()
        start = text.find('{')
        end = text.rfind('}') + 1
        if start != -1 and end > start:
            return json.loads(text[start:end])
    except Exception as e:
        print(f"Parse error: {e}")

    return {
        "title": "Research Results",
        "summary": raw_text[:400] if raw_text else "No content generated",
        "sections": [{"heading": "Overview", "content": raw_text[:1200] or "", "emoji": "📄"}],
        "key_facts": [],
        "image_queries": ["research concept", "knowledge", "technology"],
        "sources": [],
        "tags": []
    }


def fetch_images(queries):
    images = []
    for i, query in enumerate(queries[:3]):
        encoded = urllib.parse.quote(query)
        images.append({
            "url": f"https://source.unsplash.com/800x500/?{encoded}&sig={i}",
            "query": query,
            "alt": query
        })
    return images


# ─────────────────────────────────────────
# FLASK ROUTES
# ─────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/agents', methods=['GET'])
def get_agents():
    return jsonify({
        "agents": [
            {
                "id": k,
                "name": v["name"],
                "provider": v["provider"],
                "model": v["model"],
                "free": v["free"],
                "description": v["description"],
                "icon": v["icon"],
                "needs_key": v["key_env"] is not None
            }
            for k, v in AGENTS.items()
        ]
    })


@app.route('/research', methods=['POST'])
def research():
    data = request.get_json()
    topic = data.get('topic', '').strip()
    agent_id = data.get('agent', 'groq_llama3')
    api_key = data.get('api_key', '').strip() or None

    if not topic:
        return jsonify({"error": "Please provide a topic"}), 400

    try:
        raw = run_agent(agent_id, topic, api_key)
        result = parse_ai_response(raw)
        image_queries = result.get('image_queries', [topic, f"{topic} concept", f"{topic} illustration"])
        result['images'] = fetch_images(image_queries)
        cfg = AGENTS[agent_id]
        result['agent_used'] = cfg["name"]
        result['provider_used'] = cfg["provider"]
        result['icon_used'] = cfg["icon"]
        return jsonify({"success": True, "data": result})

    except urllib.error.HTTPError as e:
        body = e.read().decode('utf-8', errors='ignore')
        return jsonify({"error": f"API error {e.code}: {body[:300]}"}), 500
    except urllib.error.URLError as e:
        return jsonify({"error": f"Connection failed: {str(e.reason)}"}), 500
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/health')
def health():
    return jsonify({"status": "ok", "agents": list(AGENTS.keys())})


if __name__ == '__main__':
    app.run(debug=True, port=5000)