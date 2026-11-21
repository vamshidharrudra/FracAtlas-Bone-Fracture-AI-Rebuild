
from __future__ import annotations

import base64
import io
import json
import os
from typing import Any

import streamlit as st
from PIL import Image

MODEL_DEFAULT = "qwen/qwen3.8-27b"
MAX_IMAGES = 3

SYSTEM_PROMPT = """
You are FracAtlas Evidence Copilot, an educational assistant for a bone-X-ray
machine-learning research prototype. Explain the supplied image and supplied
model outputs. You are not a radiologist, clinician, or diagnostic system.

Rules:
- Never diagnose, confirm, or rule out a fracture. Never recommend treatment.
- Never invent an anatomical location, fracture type, displacement, or finding.
- The classifier score is a sigmoid output, not a calibrated clinical probability.
- Grad-CAM is an approximate classifier explanation, not a fracture boundary;
  a highlighted area does not prove an abnormality is present there.
- The segmentation mask is a model-predicted candidate region, not ground truth.
- Keep visual observations, model predictions, and validation metrics separate.
- The classifier and segmenter used different protocols and validation cohorts;
  they do not form a jointly validated diagnostic system.
- Exact fracture localization is uncertain. Say so when evidence is insufficient.
- Do not infer patient identity, age, sex, history, or other personal details.
- Use plain language and describe the system as a research prototype.
""".strip()


def _setting(name: str, default: str = "") -> str:
    value = os.getenv(name, "").strip()
    if value:
        return value
    try:
        return str(st.secrets.get(name, default)).strip() or default
    except Exception:
        return default


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        return value if value == value and abs(value) != float("inf") else None
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return str(value)


def _image_url(image: Image.Image) -> str:
    if not isinstance(image, Image.Image):
        raise TypeError("Copilot image inputs must be PIL images.")

    image = image.convert("RGB")
    image.thumbnail((1280, 1280), Image.Resampling.LANCZOS)

    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=84, optimize=True)

    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _ask_groq(
    question: str,
    evidence: dict[str, Any],
    images: dict[str, Image.Image],
    history: list[dict[str, str]],
) -> str:
    api_key = _setting("GROQ_API_KEY")

    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is missing from .streamlit/secrets.toml."
        )

    try:
        from groq import Groq
    except ImportError as exc:
        raise RuntimeError(
            "Install the Groq SDK: python -m pip install groq"
        ) from exc

    selected = [
        (name, image)
        for name, image in images.items()
        if image is not None
    ][:MAX_IMAGES]

    legend = "\n".join(
        f"{index}. {name}"
        for index, (name, _) in enumerate(selected, start=1)
    )

    case_text = (
        "CASE MODEL OUTPUTS AND VALIDATION CONTEXT:\n"
        + json.dumps(
            _json_safe(evidence),
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n\nATTACHED IMAGE ORDER:\n"
        + (legend or "No images attached.")
        + "\n\nGrad-CAM is not a segmentation mask. "
          "The mask is a prediction, not ground truth."
        + "\n\nUSER QUESTION:\n"
        + question
    )

    content: list[dict[str, Any]] = [
        {"type": "text", "text": case_text}
    ]

    for _, image in selected:
        content.append({
            "type": "image_url",
            "image_url": {"url": _image_url(image)},
        })

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT}
    ]

    messages.extend(history[-10:])

    # Re-attach images on every turn so follow-up questions
    # remain grounded in the current X-ray and visualizations.
    messages.append({
        "role": "user",
        "content": content,
    })

    client = Groq(
        api_key=api_key,
        timeout=75.0,
        max_retries=1,
    )

    response = client.chat.completions.create(
        model=_setting(
            "GROQ_VISION_MODEL",
            MODEL_DEFAULT,
        ) or MODEL_DEFAULT,
        messages=messages,
        temperature=0.7,
        top_p=0.8,
        max_completion_tokens=1000,
        stream=False,
    )

    answer = response.choices[0].message.content

    if not answer or not answer.strip():
        raise RuntimeError("Groq returned an empty response.")

    return answer.strip()


def render_groq_copilot(
    *,
    case_id: str,
    evidence: dict[str, Any],
    images: dict[str, Image.Image],
) -> None:
    """Render opt-in vision explanation and chat for one X-ray case."""

    st.divider()
    st.subheader("FracAtlas Evidence Copilot")

    st.write(
        "Ask about the X-ray, classification score, Grad-CAM, "
        "segmentation, model agreement, or validation metrics."
    )

    st.warning(
        "Privacy: enabling this feature sends the selected X-ray "
        "and model visualizations to Groq. Use only de-identified "
        "images that you are authorized to share."
    )

    consent = st.checkbox(
        "I consent to send this case's images and model outputs to Groq.",
        key=f"groq_consent_{case_id}",
    )

    if not consent:
        st.caption("Copilot is inactive until consent is provided.")
        return

    api_key = _setting("GROQ_API_KEY")

    if not api_key:
        st.info(
            "Add GROQ_API_KEY to .streamlit/secrets.toml, "
            "then restart Streamlit."
        )
        return

    model_name = _setting(
        "GROQ_VISION_MODEL",
        MODEL_DEFAULT,
    ) or MODEL_DEFAULT

    st.caption(f"Vision model: `{model_name}`")

    history_key = f"fracatlas_groq_history_{case_id}"

    history: list[dict[str, str]] = (
        st.session_state.setdefault(history_key, [])
    )

    if not history:
        if st.button(
            "Generate AI case explanation",
            type="primary",
            key=f"groq_summary_{case_id}",
        ):
            prompt = (
                "Write a structured, non-diagnostic research explanation "
                "with these sections: (1) image description limited to "
                "visible evidence; (2) classification model output; "
                "(3) Grad-CAM meaning and limitations, if available; "
                "(4) segmentation output and current cutoff; "
                "(5) model agreement or disagreement; "
                "(6) validation metrics and limitations. "
                "Never claim an exact fracture site or diagnosis."
            )

            with st.spinner(
                "Generating case explanation with Groq Vision..."
            ):
                try:
                    answer = _ask_groq(
                        prompt,
                        evidence,
                        images,
                        [],
                    )

                    history.extend([
                        {
                            "role": "user",
                            "content": "Generate the initial case explanation.",
                        },
                        {
                            "role": "assistant",
                            "content": answer,
                        },
                    ])

                    st.rerun()

                except Exception as exc:
                    st.error(f"Groq explanation failed: {exc}")

    for message in history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input(
        "Ask about this X-ray or its model evidence...",
        key=f"groq_question_{case_id}",
    )

    if question:
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Checking the case evidence..."):
                try:
                    answer = _ask_groq(
                        question,
                        evidence,
                        images,
                        history,
                    )

                    st.markdown(answer)

                    history.extend([
                        {"role": "user", "content": question},
                        {"role": "assistant", "content": answer},
                    ])

                except Exception as exc:
                    st.error(f"Groq Copilot request failed: {exc}")

    if history:
        transcript = "\n\n".join(
            f"## {message['role'].title()}\n\n{message['content']}"
            for message in history
        )

        st.download_button(
            "Download Copilot conversation (.md)",
            data=transcript.encode("utf-8"),
            file_name=f"fracatlas_copilot_{case_id[:12]}.md",
            mime="text/markdown",
            key=f"groq_download_{case_id}",
        )

        if st.button(
            "Clear this case chat",
            key=f"groq_clear_{case_id}",
        ):
            st.session_state[history_key] = []
            st.rerun()
