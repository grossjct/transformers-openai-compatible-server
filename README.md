# transformer-server

Minimal OpenAI-compatible chat completions server backed by [Hugging Face `transformers`](https://github.com/huggingface/transformers). Useful for local experiments where you want a drop-in replacement for an OpenAI endpoint without running vLLM.

## Usage

```bash
# Install (with uv)
uv sync

# Start the server (defaults to microsoft/Phi-3-mini-4k-instruct on port 8000)
uv run transformer-server

# Use a different model or port
uv run transformer-server --model mistralai/Mistral-7B-Instruct-v0.3 --port 9000
```

### Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET`  | `/v1/models` | List loaded model |
| `POST` | `/v1/chat/completions` | OpenAI-compatible chat |

### Example — curl

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Hello!"}]}'
```

### Example — OpenAI Python SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")
resp = client.chat.completions.create(
    model="local",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(resp.choices[0].message.content)
```

## Notes

- Streaming (`"stream": true`) is not supported.
- Token counts in the response are always 0 (not computed).
- Models must have a chat template in their tokenizer config (all modern instruct models do).
- GPU is used automatically via `device_map="auto"` when available.
