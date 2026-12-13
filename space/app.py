"""SINA-2.0 — medical reasoning demo on Hugging Face Spaces (ZeroGPU)."""
from __future__ import annotations

import os

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    import spaces
except ImportError:  # local run without the Spaces runtime
    class spaces:  # type: ignore
        @staticmethod
        def GPU(*args, **kwargs):
            def decorate(fn):
                return fn

            return decorate if not args or not callable(args[0]) else args[0]


MODEL_ID = os.environ.get("SINA_MODEL_ID", "AliNadhir/SINA-Medical-Reasoning-LLM-V2")
MAX_INPUT_CHARS = 6000

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=False, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
).eval()

EXAMPLE_QUESTION = (
    "A 3-year-old boy has fatigue and yellow skin for 3 days. "
    "Which is the most likely diagnosis?"
)
EXAMPLE_OPTIONS = "A. Hepatitis A\nB. Gilbert syndrome\nC. Choledochal cyst\nD. Wilson disease"


@spaces.GPU(duration=120)
def respond(question: str, options: str, max_new_tokens: int):
    try:
        question = (question or "").strip()[:MAX_INPUT_CHARS]
        if not question:
            return "", "Enter a clinical question first."

        content = question
        options = (options or "").strip()
        if options:
            content += "\n\nOptions:\n" + options

        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)

        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=int(max_new_tokens),
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        text = tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        reasoning, separator, answer = text.rpartition("</think>")
        if not separator:
            return "", text.strip()
        return reasoning.strip(), answer.strip()
    except Exception as exc:  # surface the cause in the UI instead of a bare error
        import traceback

        detail = traceback.format_exc()[-1500:]
        return "", f"{type(exc).__name__}: {exc}\n\n{detail}"


with gr.Blocks(title="SINA-2.0 — Medical Reasoning") as demo:
    gr.Markdown(
        "# SINA-2.0\n"
        "Medical reasoning in a Looped Transformer. The model writes a reasoning trace, "
        "then an answer. Research demo; not medical advice."
    )
    question = gr.Textbox(
        label="Clinical question", lines=4, value=EXAMPLE_QUESTION,
        placeholder="Describe the case and ask your question.",
    )
    options = gr.Textbox(
        label="Answer options (optional)", lines=4, value=EXAMPLE_OPTIONS,
        placeholder="A. ...\nB. ...\nC. ...\nD. ...",
    )
    max_new_tokens = gr.Slider(
        minimum=256, maximum=1536, value=1536, step=128,
        label="Maximum generated tokens (reasoning included; ZeroGPU 120 s limit)",
    )
    submit = gr.Button("Reason", variant="primary")
    reasoning = gr.Textbox(label="Reasoning trace", lines=12)
    answer = gr.Textbox(label="Answer", lines=4)
    submit.click(respond, [question, options, max_new_tokens], [reasoning, answer])
    gr.Markdown(
        "[Model card](https://huggingface.co/AliNadhir/SINA-Medical-Reasoning-LLM-V2) · "
        "[Code](https://github.com/Ali-Nadhir/SINA-Medical-Reasoning-LLM)"
    )

if __name__ == "__main__":
    demo.queue(max_size=4).launch()
