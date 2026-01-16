# 🧠 Hybrid Multimodal Visual Question Answering (VQA) System

This project is a **hybrid multimodal AI application** that answers natural-language questions about images by combining **computer vision** and **natural language processing** models.
The system intelligently routes queries between two vision–language models to balance **speed, accuracy, and reasoning quality.**

## 🚀 Key Features

- 📷 **Image + Text Input:** Upload an image and ask questions about it

- ⚡ **Fast Factual Answers** using ViLT (Vision-and-Language Transformer)

- ✍️ **Generative Reasoning & Descriptions** using BLIP

- 🔁 **Confidence-Based Model Routing**

   - High-confidence queries → ViLT

   - Low-confidence or reasoning-heavy queries → BLIP

- 🖼️ **Image Captioning Fallback** for better contextual understanding

- 🌐 **Web-based Interface** built with Gradio

- ☁️ **Deployed on Hugging Face Spaces**

## 🧩 System Architecture

Image + Question
        │
        ▼
   ViLT (Fast VQA)
        │
        ├── High Confidence → Answer Returned
        │
        ▼
   BLIP (Generative Reasoning + Captioning)
        │
        ▼
     Final Answer + Context

## 🛠️ Tech Stack

- **Programming Language:** Python

- **Frameworks & Libraries:**

   - PyTorch

   - Hugging Face Transformers

   - Gradio

   - Pillow (PIL)

- **Models Used:**

   - dandelin/vilt-b32-finetuned-vqa

   - Salesforce/blip-vqa-base


## 🧪 Example Use Cases

- Object and scene understanding

- Counting and color-based questions

- Activity recognition

- Descriptive reasoning about images

- Educational and demonstrative multimodal AI applications

## ⚖️ Responsible AI & Disclaimer

This application is designed with **ethical and privacy-aware AI principles** in mind.

## 🔒 What the system CAN do

- Describe **visible attributes** (objects, colors, actions, scenes)

- Answer **general, non-sensitive questions** about images

- Work with images of objects, vehicles, animals, and fictional characters

## 🚫 What the system DOES NOT do

- Identify or recognize **real people** in images

- Confirm whether a person is a **celebrity or public figure**

- Infer **personal, sensitive, or private attributes,** including but not limited to:

   - Name or identity

   - Age, religion, caste, ethnicity

   - Health status

   - Socioeconomic condition

### 📌 Important Notes

- Images of real individuals are treated **only as visual scenes,** not identities

- Any mention of brands, vehicles, or characters is **best-effort and non-guaranteed**

- The system does **not perform face recognition** and **has no external data access**

This design aligns with **responsible AI practices** and helps ensure privacy, fairness, and safe deployment.

## 🧠 Learning Outcomes

Through this project, the following concepts are demonstrated:

- Multimodal AI (Vision + Language fusion)

- Vision–Language Transformers (ViLT, BLIP)

- Confidence-based decision systems

- Generative vs classification-based model behavior

- End-to-end AI application deployment

- Ethical considerations in real-world AI systems

## 📌 Deployment

The application is deployed using **Hugging Face Spaces,** enabling:

- Server-side execution

- No manual infrastructure or port management

- Public access via a shareable URL

## 📄 License

This project is intended for **educational and demonstrative purposes.**

Model licenses follow the respective Hugging Face model repositories.