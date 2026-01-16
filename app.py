import torch
import gradio as gr
from PIL import Image
from transformers import (
    ViltProcessor,
    ViltForQuestionAnswering,
    BlipProcessor,
    BlipForConditionalGeneration
)

import warnings
warnings.warn("This is a warning message")

# -----------------------------
# Device
# -----------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------------
# Load ViLT (fast factual VQA)
# -----------------------------
vilt_processor = ViltProcessor.from_pretrained(
    "dandelin/vilt-b32-finetuned-vqa"
)
vilt_model = ViltForQuestionAnswering.from_pretrained(
    "dandelin/vilt-b32-finetuned-vqa"
).to(device)

# -----------------------------
# Load BLIP (generative reasoning)
# -----------------------------
blip_processor = BlipProcessor.from_pretrained(
    "Salesforce/blip-vqa-base"
)
blip_model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-vqa-base"
).to(device)

# -----------------------------
# ViLT inference with confidence
# -----------------------------
def vilt_answer_with_confidence(image, question):
    encoding = vilt_processor(
        image, question, return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        outputs = vilt_model(**encoding)

    logits = outputs.logits
    probs = torch.softmax(logits, dim=-1)
    confidence, idx = probs.max(dim=-1)

    answer = vilt_model.config.id2label[idx.item()]
    return answer, confidence.item()

# -----------------------------
# BLIP answer generation
# -----------------------------
def blip_answer(image, question):
    inputs = blip_processor(
        image, question, return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        output_ids = blip_model.generate(
            **inputs,
            max_new_tokens=40
        )

    return blip_processor.decode(
        output_ids[0], skip_special_tokens=True
    )

# -----------------------------
# BLIP caption fallback
# -----------------------------
def blip_caption(image):
    inputs = blip_processor(
        image, "", return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        output_ids = blip_model.generate(
            **inputs,
            max_new_tokens=40
        )

    return blip_processor.decode(
        output_ids[0], skip_special_tokens=True
    )

# -----------------------------
# Hybrid VQA Logic
# -----------------------------
def hybrid_vqa(image, question):
    if image is None or question.strip() == "":
        return "Please upload an image and ask a question."

    # ViLT (fast attempt)
    vilt_ans, conf = vilt_answer_with_confidence(image, question)

    # Threshold can be tuned (0.6–0.7 works well)
    if conf >= 0.6:
        return f"""
### 🧠 Answer (ViLT – Fast & Confident)

**Answer:** {vilt_ans}  
**Confidence:** {conf:.2f}

_Model used: ViLT (classification-based VQA)_
"""

    # BLIP fallback (reasoning)
    blip_ans = blip_answer(image, question)
    caption = blip_caption(image)

    return f"""
### 🧠 Answer (BLIP – Generative Reasoning)

**Answer:** {blip_ans}

### 🖼️ Image Understanding
{caption}

_Low ViLT confidence ({conf:.2f}) → Used BLIP for richer reasoning_
"""

# -----------------------------
# Gradio Interface
# -----------------------------
iface = gr.Interface(
    fn=hybrid_vqa,
    inputs=[
        gr.Image(type="pil", label="Upload Image"),
        gr.Textbox(
            label="Ask a question about the image",
            placeholder="e.g. What is the person doing?"
        )
    ],
    outputs=gr.Markdown(),
    title="🤖 Hybrid Multimodal VQA (ViLT + BLIP)",
    description=(
        "A hybrid Visual Question Answering system that combines "
        "ViLT for fast factual answers and BLIP for generative reasoning "
        "with automatic confidence-based fallback."
    ),
)

# -----------------------------
# Launch App
# -----------------------------
iface.launch()
