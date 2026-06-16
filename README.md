# Nebius Token Factory Chat

Nebius Token Factory Chat is a polished Streamlit application for working with Nebius Token Factory language and image-generation models from one interface. It gives you a practical chat workspace, custom instruction presets, image generation controls, reasoning visibility, export tools, and usage analytics without storing API keys in the repository.

Live project website: https://tirth1263.github.io/nebius-chat/

Repository: https://github.com/tirth1263/nebius-chat

## Why this project stands out

This project is designed as a complete AI studio rather than a minimal API demo. You can move between chat, image generation, and analytics from the sidebar, tune the important parameters, preserve conversation context, export sessions, and keep track of token usage as you experiment.

## Features

### Chat capabilities

- Multi-model chat with DeepSeek-R1-0528 and Qwen3-235B-A22B presets.
- Custom model ID support for any compatible Nebius Token Factory chat model.
- Conversation memory with full message history for context-aware replies.
- Custom system instructions and ready-made templates for general assistance, creative writing, business support, language tutoring, and technical guidance.
- Generation controls for temperature, top-p, max tokens, presence penalty, top-k, and optional advanced JSON payloads.
- Thinking visualization with an expandable reasoning section when the model returns reasoning metadata or `<think>...</think>` content.

### Image generation

- Image model presets for Flux Schnell, Flux Dev, and SDXL.
- Custom image model ID support.
- Output format options for PNG, JPG, JPEG, and WebP.
- Image controls for width, height, inference steps, negative prompt, seed, and optional advanced JSON payloads.
- LoRA support through optional model path and scale fields.
- In-app gallery with generated image previews and download buttons.

### Analytics and management

- Token tracking for prompt, completion, and total usage.
- Conversation and image-generation counters.
- Average tokens per conversation.
- Model-level usage table.
- Session export as JSON.
- One-click conversation clearing.

## API integration

The app communicates with the Nebius Token Factory API using bearer-token authentication:

```text
POST https://api.tokenfactory.nebius.com/v1/chat/completions
POST https://api.tokenfactory.nebius.com/v1/images/generations
```

The API key can be provided in three ways:

- Sidebar password field.
- `.env` file with `NEBIUS_API_KEY`.
- Streamlit secrets with `NEBIUS_API_KEY`.

No API key is committed to the repository.

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/tirth1263/nebius-chat.git
cd nebius-chat
```

### 2. Install dependencies

Using uv:

```bash
uv sync
```

Using pip:

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

Create a local `.env` file:

```bash
cp .env.example .env
```

On Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

Then edit `.env`:

```text
NEBIUS_API_KEY=your_api_key_here
```

You can also paste the API key directly into the sidebar at runtime.

### 4. Run the app

```bash
streamlit run app.py
```

The app will open in your browser at Streamlit's local development URL.

## Usage

### Chat mode

1. Select `Chat` from the tool selector.
2. Choose DeepSeek-R1-0528, Qwen3-235B-A22B, or enter a custom model ID.
3. Adjust temperature, top-p, max tokens, presence penalty, and top-k.
4. Pick an instruction preset or write your own system prompt.
5. Start chatting with Nebius Token Factory.
6. Expand the reasoning panel when the model returns thinking output.

### Image generation mode

1. Select `Image Generation`.
2. Choose Flux Schnell, Flux Dev, SDXL, or enter a custom model ID.
3. Configure size, format, inference steps, negative prompt, seed, and LoRA settings.
4. Enter a prompt and generate the image.
5. Preview and download the result from the gallery.

### Analytics mode

Open `Analytics` to review conversations, generated images, token totals, average tokens per conversation, and model-specific usage.

## Architecture

### Core class

`NebiusStudioChat` in `app.py` centralizes API access:

- `send_message()` sends chat-completion requests and extracts content, thinking output, and usage.
- `generate_image()` sends image-generation requests and normalizes base64 or URL image responses.
- `headers` builds bearer-token request headers.

### Session management

Streamlit session state stores:

- Chat messages.
- Token usage records.
- Generated image metadata and image bytes.

### UI structure

- Sidebar: API key, tool selection, endpoints, export, and clearing controls.
- Chat view: model selection, instruction presets, advanced parameters, and chat history.
- Image view: prompt controls, image parameters, LoRA controls, and gallery.
- Analytics view: metrics, token chart, and model usage table.

## Supported parameters

### Chat

- Temperature: `0.0` to `1.0`.
- Top-p: `0.1` to `1.0`.
- Max tokens: `50` to `4000`.
- Presence penalty: `0.0` to `2.0`.
- Top-k: `1` to `100`.
- Advanced JSON: optional object merged into the API payload.

### Image generation

- Width and height presets from `512` to `1536`.
- Output formats: PNG, JPG, JPEG, WebP.
- Inference steps: `1` to `60`.
- Negative prompt.
- Fixed seed.
- LoRA path and scale.
- Advanced JSON: optional object merged into the API payload.

## Deployment

### Streamlit Community Cloud

1. Push this repository to GitHub.
2. Open Streamlit Community Cloud.
3. Create a new app from `tirth1263/nebius-chat`.
4. Set the main file path to `app.py`.
5. Add `NEBIUS_API_KEY` in app secrets.
6. Deploy.

### Render

This repository includes `render.yaml` and a `Procfile`.

1. Create a new Render web service from the GitHub repository.
2. Use Python as the runtime.
3. Set `NEBIUS_API_KEY` as an environment variable.
4. Deploy with:

```bash
streamlit run app.py --server.port=$PORT --server.address=0.0.0.0
```

### Docker

```bash
docker build -t nebius-chat .
docker run -p 8501:8501 --env-file .env nebius-chat
```

## Security notes

- Do not commit `.env` or `.streamlit/secrets.toml`.
- Use platform secrets for production deployments.
- The public GitHub Pages website is a project page; the Streamlit runtime should be deployed to a Python-capable host such as Streamlit Community Cloud, Render, or Docker.

## Contributing

1. Fork the repository.
2. Create a feature branch:

```bash
git checkout -b feature/amazing-feature
```

3. Commit your changes:

```bash
git commit -m "Add amazing feature"
```

4. Push to your branch:

```bash
git push origin feature/amazing-feature
```

5. Open a pull request.

## License

This project is released under the MIT License.
