from __future__ import annotations

import base64
import json
import os
import re
from datetime import datetime, timezone
from typing import Any

import pandas as pd
import requests
import streamlit as st
from dotenv import load_dotenv


load_dotenv()

CHAT_ENDPOINT = "https://api.tokenfactory.nebius.com/v1/chat/completions"
IMAGE_ENDPOINT = "https://api.tokenfactory.nebius.com/v1/images/generations"

CHAT_MODELS = {
    "DeepSeek-R1-0528": "deepseek-ai/DeepSeek-R1-0528",
    "Qwen3-235B-A22B": "Qwen/Qwen3-235B-A22B",
}

IMAGE_MODELS = {
    "Flux Schnell": "black-forest-labs/flux-schnell",
    "Flux Dev": "black-forest-labs/flux-dev",
    "SDXL": "stability-ai/sdxl",
}

PRESET_INSTRUCTIONS = {
    "Default": "You are a helpful, accurate, and concise AI assistant.",
    "Creative Writer": (
        "You are a vivid creative writing partner. Help with storytelling, "
        "character voice, structure, and polished prose while preserving the user's intent."
    ),
    "Business Assistant": (
        "You are a practical business assistant. Give structured, professional advice, "
        "call out tradeoffs, and keep recommendations actionable."
    ),
    "Language Tutor": (
        "You are a patient language tutor. Explain patterns clearly, give examples, "
        "and adapt feedback to the learner's level."
    ),
    "Technical Expert": (
        "You are a senior technical expert. Explain systems precisely, provide "
        "implementation-ready guidance, and note assumptions when details are missing."
    ),
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_secret(name: str) -> str:
    try:
        return str(st.secrets.get(name, ""))
    except Exception:
        return ""


def get_configured_api_key() -> str:
    return os.getenv("NEBIUS_API_KEY", "") or read_secret("NEBIUS_API_KEY")


def parse_json_object(raw: str, label: str) -> dict[str, Any]:
    if not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} must be valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{label} must be a JSON object.")
    return parsed


def split_thinking(content: str, message: dict[str, Any]) -> tuple[str, str]:
    thinking = (
        message.get("reasoning_content")
        or message.get("reasoning")
        or message.get("thoughts")
        or ""
    )
    if thinking:
        return content, str(thinking)

    match = re.search(r"<think>(.*?)</think>", content, flags=re.DOTALL | re.IGNORECASE)
    if not match:
        return content, ""

    cleaned = (content[: match.start()] + content[match.end() :]).strip()
    return cleaned, match.group(1).strip()


class NebiusStudioChat:
    def __init__(
        self,
        api_key: str,
        chat_endpoint: str = CHAT_ENDPOINT,
        image_endpoint: str = IMAGE_ENDPOINT,
        timeout: int = 120,
    ) -> None:
        self.api_key = api_key
        self.chat_endpoint = chat_endpoint
        self.image_endpoint = image_endpoint
        self.timeout = timeout

    @property
    def headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def send_message(
        self,
        messages: list[dict[str, str]],
        model: str,
        temperature: float,
        top_p: float,
        max_tokens: int,
        presence_penalty: float,
        top_k: int,
        extra_payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "presence_penalty": presence_penalty,
            "top_k": top_k,
        }
        if extra_payload:
            payload.update(extra_payload)

        response = requests.post(
            self.chat_endpoint,
            headers=self.headers,
            json=payload,
            timeout=self.timeout,
        )
        response.raise_for_status()
        data = response.json()

        choice = data.get("choices", [{}])[0]
        message = choice.get("message", {})
        content = str(message.get("content", "") or "")
        content, thinking = split_thinking(content, message)

        return {
            "content": content,
            "thinking": thinking,
            "usage": data.get("usage", {}),
            "raw": data,
        }

    def generate_image(
        self,
        prompt: str,
        model: str,
        width: int,
        height: int,
        output_format: str,
        inference_steps: int,
        negative_prompt: str,
        seed: int | None,
        lora_path: str,
        lora_scale: float,
        extra_payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "n": 1,
            "width": width,
            "height": height,
            "size": f"{width}x{height}",
            "response_format": "b64_json",
            "output_format": output_format.lower(),
            "num_inference_steps": inference_steps,
        }
        if negative_prompt:
            payload["negative_prompt"] = negative_prompt
        if seed is not None:
            payload["seed"] = seed
        if lora_path:
            payload["loras"] = [{"path": lora_path, "scale": lora_scale}]
        if extra_payload:
            payload.update(extra_payload)

        response = requests.post(
            self.image_endpoint,
            headers=self.headers,
            json=payload,
            timeout=self.timeout,
        )
        response.raise_for_status()
        data = response.json()
        image_item = data.get("data", [{}])[0]
        image_bytes = None
        image_url = image_item.get("url")

        if image_item.get("b64_json"):
            image_bytes = base64.b64decode(image_item["b64_json"])
        elif image_url:
            download = requests.get(image_url, timeout=self.timeout)
            download.raise_for_status()
            image_bytes = download.content

        return {
            "bytes": image_bytes,
            "url": image_url,
            "format": output_format.lower(),
            "raw": data,
        }


def initialise_state() -> None:
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("usage_records", [])
    st.session_state.setdefault("generated_images", [])


def build_chat_messages(system_prompt: str) -> list[dict[str, str]]:
    messages = [{"role": "system", "content": system_prompt}]
    for item in st.session_state.messages:
        if item["role"] in {"user", "assistant"}:
            messages.append({"role": item["role"], "content": item.get("content", "")})
    return messages


def add_usage_record(mode: str, model: str, usage: dict[str, Any]) -> None:
    st.session_state.usage_records.append(
        {
            "mode": mode,
            "model": model,
            "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
            "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
            "total_tokens": int(usage.get("total_tokens", 0) or 0),
            "created_at": utc_now(),
        }
    )


def usage_summary() -> dict[str, Any]:
    records = st.session_state.usage_records
    total_tokens = sum(item["total_tokens"] for item in records)
    total_conversations = len([m for m in st.session_state.messages if m["role"] == "user"])
    return {
        "total_conversations": total_conversations,
        "total_generations": len(st.session_state.generated_images),
        "prompt_tokens": sum(item["prompt_tokens"] for item in records),
        "completion_tokens": sum(item["completion_tokens"] for item in records),
        "total_tokens": total_tokens,
        "average_tokens_per_conversation": round(total_tokens / total_conversations, 2)
        if total_conversations
        else 0,
    }


def export_payload() -> str:
    return json.dumps(
        {
            "exported_at": utc_now(),
            "messages": st.session_state.messages,
            "usage": st.session_state.usage_records,
            "images": [
                {
                    "prompt": item["prompt"],
                    "model": item["model"],
                    "format": item["format"],
                    "created_at": item["created_at"],
                }
                for item in st.session_state.generated_images
            ],
            "summary": usage_summary(),
        },
        indent=2,
    )


def render_header() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background: radial-gradient(circle at top left, rgba(11, 123, 185, 0.18), transparent 34%),
                        linear-gradient(135deg, #0d1117 0%, #111827 48%, #101318 100%);
            color: #f8fafc;
        }
        [data-testid="stSidebar"] {
            background: #0f172a;
            border-right: 1px solid rgba(148, 163, 184, 0.16);
        }
        div[data-testid="stMetric"] {
            background: rgba(15, 23, 42, 0.76);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 8px;
            padding: 0.85rem;
        }
        .api-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            border: 1px solid rgba(34, 197, 94, 0.34);
            color: #bbf7d0;
            background: rgba(22, 101, 52, 0.22);
            border-radius: 999px;
            padding: 0.25rem 0.7rem;
            font-size: 0.85rem;
            margin-bottom: 0.65rem;
        }
        .muted {
            color: #cbd5e1;
        }
        code {
            color: #93c5fd;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<span class="api-pill">Nebius Token Factory API</span>', unsafe_allow_html=True)
    st.title("Nebius Token Factory Chat")
    st.markdown(
        '<p class="muted">A Streamlit workspace for chat completions, image generation, '
        "custom instructions, model reasoning views, and usage analytics.</p>",
        unsafe_allow_html=True,
    )


def render_sidebar() -> dict[str, Any]:
    st.sidebar.title("Control Center")
    configured_key = get_configured_api_key()
    entered_key = st.sidebar.text_input(
        "Nebius API key",
        value=configured_key,
        type="password",
        help="Use the sidebar, .env, or Streamlit secrets. The key is never written to the repository.",
    )

    tool = st.sidebar.radio(
        "Tool",
        options=["Chat", "Image Generation", "Analytics"],
        index=0,
    )

    st.sidebar.divider()
    timeout = st.sidebar.slider("Request timeout", 30, 300, 120, step=15)
    chat_endpoint = st.sidebar.text_input("Chat endpoint", CHAT_ENDPOINT)
    image_endpoint = st.sidebar.text_input("Image endpoint", IMAGE_ENDPOINT)

    if st.sidebar.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.sidebar.download_button(
        "Export session JSON",
        data=export_payload(),
        file_name="nebius-chat-session.json",
        mime="application/json",
        use_container_width=True,
    )

    return {
        "api_key": entered_key,
        "tool": tool,
        "timeout": timeout,
        "chat_endpoint": chat_endpoint,
        "image_endpoint": image_endpoint,
    }


def render_chat(client: NebiusStudioChat) -> None:
    st.subheader("Chat")
    col_model, col_custom = st.columns([1, 1])
    with col_model:
        model_label = st.selectbox("Model", list(CHAT_MODELS.keys()))
    with col_custom:
        custom_model = st.text_input("Custom model ID", placeholder="Optional")
    model = custom_model.strip() or CHAT_MODELS[model_label]

    preset_name = st.selectbox("Instruction preset", list(PRESET_INSTRUCTIONS.keys()))
    system_prompt = st.text_area(
        "System instructions",
        value=PRESET_INSTRUCTIONS[preset_name],
        height=110,
    )

    with st.expander("Generation parameters", expanded=False):
        col_a, col_b, col_c = st.columns(3)
        temperature = col_a.slider("Temperature", 0.0, 1.0, 0.6, 0.05)
        top_p = col_b.slider("Top-p", 0.1, 1.0, 0.9, 0.05)
        max_tokens = col_c.slider("Max tokens", 50, 4000, 700, 50)
        col_d, col_e = st.columns(2)
        presence_penalty = col_d.slider("Presence penalty", 0.0, 2.0, 0.63, 0.01)
        top_k = col_e.slider("Top-k", 1, 100, 51, 1)
        extra_payload_raw = st.text_area(
            "Advanced JSON payload",
            placeholder='{"frequency_penalty": 0.2}',
            height=90,
        )

    for item in st.session_state.messages:
        with st.chat_message(item["role"]):
            if item.get("thinking"):
                with st.expander("View model thinking"):
                    st.markdown(item["thinking"])
            st.markdown(item.get("content", ""))

    prompt = st.chat_input("Ask Nebius Token Factory...")
    if not prompt:
        return

    st.session_state.messages.append({"role": "user", "content": prompt, "created_at": utc_now()})
    with st.chat_message("user"):
        st.markdown(prompt)

    try:
        extra_payload = parse_json_object(extra_payload_raw, "Advanced JSON payload")
        chat_messages = build_chat_messages(system_prompt)
        with st.chat_message("assistant"):
            with st.spinner("Generating response..."):
                result = client.send_message(
                    messages=chat_messages,
                    model=model,
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=max_tokens,
                    presence_penalty=presence_penalty,
                    top_k=top_k,
                    extra_payload=extra_payload,
                )
            if result["thinking"]:
                with st.expander("View model thinking"):
                    st.markdown(result["thinking"])
            st.markdown(result["content"] or "_No text returned._")

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": result["content"],
                "thinking": result["thinking"],
                "model": model,
                "usage": result["usage"],
                "created_at": utc_now(),
            }
        )
        add_usage_record("chat", model, result["usage"])
    except requests.HTTPError as exc:
        detail = exc.response.text if exc.response is not None else str(exc)
        st.error(f"Nebius API request failed: {detail}")
    except Exception as exc:
        st.error(str(exc))


def render_image_generation(client: NebiusStudioChat) -> None:
    st.subheader("Image Generation")
    col_model, col_custom = st.columns([1, 1])
    with col_model:
        model_label = st.selectbox("Image model", list(IMAGE_MODELS.keys()))
    with col_custom:
        custom_model = st.text_input("Custom image model ID", placeholder="Optional")
    model = custom_model.strip() or IMAGE_MODELS[model_label]

    prompt = st.text_area("Prompt", height=130, placeholder="Describe the image you want to create...")
    negative_prompt = st.text_area("Negative prompt", height=80, placeholder="Optional")

    with st.expander("Image parameters", expanded=True):
        col_a, col_b, col_c = st.columns(3)
        width = col_a.select_slider("Width", options=[512, 768, 1024, 1216, 1344, 1536], value=1024)
        height = col_b.select_slider("Height", options=[512, 768, 1024, 1216, 1344, 1536], value=1024)
        output_format = col_c.selectbox("Format", ["PNG", "JPG", "JPEG", "WEBP"], index=0)
        col_d, col_e = st.columns(2)
        inference_steps = col_d.slider("Inference steps", 1, 60, 28, 1)
        seed_enabled = col_e.toggle("Use fixed seed", value=False)
        seed = col_e.number_input("Seed", min_value=0, max_value=2_147_483_647, value=42) if seed_enabled else None

        st.markdown("LoRA")
        lora_col_a, lora_col_b = st.columns([2, 1])
        lora_path = lora_col_a.text_input("LoRA model path", placeholder="Optional")
        lora_scale = lora_col_b.slider("LoRA scale", 0.0, 2.0, 1.0, 0.05)
        extra_payload_raw = st.text_area(
            "Advanced JSON payload",
            placeholder='{"guidance_scale": 7.5}',
            height=90,
        )

    generate = st.button("Generate image", type="primary", use_container_width=True)
    if generate:
        if not prompt.strip():
            st.warning("Enter an image prompt first.")
            return
        try:
            extra_payload = parse_json_object(extra_payload_raw, "Advanced JSON payload")
            with st.spinner("Creating image..."):
                result = client.generate_image(
                    prompt=prompt,
                    model=model,
                    width=width,
                    height=height,
                    output_format=output_format,
                    inference_steps=inference_steps,
                    negative_prompt=negative_prompt,
                    seed=seed,
                    lora_path=lora_path,
                    lora_scale=lora_scale,
                    extra_payload=extra_payload,
                )
            st.session_state.generated_images.insert(
                0,
                {
                    "prompt": prompt,
                    "model": model,
                    "format": result["format"],
                    "bytes": result["bytes"],
                    "url": result["url"],
                    "created_at": utc_now(),
                },
            )
        except requests.HTTPError as exc:
            detail = exc.response.text if exc.response is not None else str(exc)
            st.error(f"Nebius image request failed: {detail}")
        except Exception as exc:
            st.error(str(exc))

    if st.session_state.generated_images:
        st.markdown("### Gallery")
    for index, item in enumerate(st.session_state.generated_images):
        with st.container(border=True):
            st.caption(f"{item['model']} - {item['created_at']}")
            if item.get("bytes"):
                st.image(item["bytes"], caption=item["prompt"], use_container_width=True)
                st.download_button(
                    "Download image",
                    data=item["bytes"],
                    file_name=f"nebius-image-{index + 1}.{item['format']}",
                    mime=f"image/{item['format'].replace('jpg', 'jpeg')}",
                    key=f"download-image-{index}",
                    use_container_width=True,
                )
            elif item.get("url"):
                st.image(item["url"], caption=item["prompt"], use_container_width=True)
            else:
                st.warning("The API response did not include image bytes or a URL.")


def render_analytics() -> None:
    st.subheader("Usage Statistics")
    summary = usage_summary()
    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric("Conversations", summary["total_conversations"])
    col_b.metric("Images", summary["total_generations"])
    col_c.metric("Total tokens", summary["total_tokens"])
    col_d.metric("Avg tokens/chat", summary["average_tokens_per_conversation"])

    if not st.session_state.usage_records:
        st.info("Usage data will appear after chat responses are generated.")
        return

    frame = pd.DataFrame(st.session_state.usage_records)
    st.markdown("### Token usage over time")
    st.bar_chart(frame[["prompt_tokens", "completion_tokens", "total_tokens"]])

    st.markdown("### Model statistics")
    grouped = (
        frame.groupby("model", as_index=False)
        .agg(
            calls=("model", "count"),
            prompt_tokens=("prompt_tokens", "sum"),
            completion_tokens=("completion_tokens", "sum"),
            total_tokens=("total_tokens", "sum"),
        )
        .sort_values("total_tokens", ascending=False)
    )
    st.dataframe(grouped, use_container_width=True, hide_index=True)


def main() -> None:
    st.set_page_config(
        page_title="Nebius Token Factory Chat",
        page_icon="N",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    initialise_state()
    render_header()
    config = render_sidebar()

    if not config["api_key"]:
        st.warning("Add your Nebius Token Factory API key in the sidebar or set NEBIUS_API_KEY.")
        st.info("You can still explore the interface, but API calls require a valid key.")

    client = NebiusStudioChat(
        api_key=config["api_key"],
        chat_endpoint=config["chat_endpoint"],
        image_endpoint=config["image_endpoint"],
        timeout=config["timeout"],
    )

    if config["tool"] == "Chat":
        render_chat(client)
    elif config["tool"] == "Image Generation":
        render_image_generation(client)
    else:
        render_analytics()


if __name__ == "__main__":
    main()
