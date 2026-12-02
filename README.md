# Arabic LLM Fine-Tuning (Qwen-2.5-7B)

This project demonstrates the local fine-tuning of a 7-Billion parameter Large Language Model (Qwen-2.5-7B) specifically for Arabic instruction-following tasks.

## 🛠️ Tech Stack & Tools
*   **Model:** Qwen-2.5-7B (4-bit quantized)
*   **Fine-Tuning Framework:** Unsloth (QLoRA)
*   **Dataset:** CIDAR (Culturally Relevant Instruction Dataset for Arabic)
*   **Environment:** Python, PyTorch, Hugging Face Transformers

## 🚀 What this script does
1. Loads the Qwen-2.5-7B model in 4-bit.
2. Applies LoRA adapters for memory-efficient fine-tuning.
3. Trains the model on Arabic instruction/response pairs.
4. Saves the adapters and generates an Arabic response.

## 📊 Results
The model successfully learned to answer Arabic prompts. For example:
*   **Prompt:** "ما هي عاصمة المملكة العربية السعودية؟" (What is the capital of Saudi Arabia?)
*   **Output:** "الرياض." (Riyadh)

## 🖥️ The Web Application (Streamlit + LangChain)
I also built a local web interface for this model. Users can upload an Arabic PDF, and the AI will read the document and answer questions based on its content (RAG Architecture).

**Run the app locally:**
`streamlit run app.py`

## 🚀 v2.0 Update (Based on Expert Feedback)
After receiving feedback regarding Arabic RTL text extraction and embedding limitations, I completely upgraded the pipeline:
*   **PDF Extraction:** Switched from `PyPDFLoader` to `PyMuPDFLoader` for flawless Arabic text formatting.
*   **Embeddings:** Upgraded to `intfloat/multilingual-e5-base` for superior semantic search.
*   **Generation:** Switched to **Ollama (Qwen 2.5-14B)** running locally, combined with a strict Prompt Template to enforce concise, accurate Arabic answers without hallucinations.

*Tested on a 10-page World Bank Economic Report in Arabic. The AI successfully extracted specific data points (e.g., "Arabic represents <1% of AI training data") perfectly.*

<img width="1138" height="676" alt="Screenshot 2026-12-02 204620" src="https://github.com/user-attachments/assets/c1ac4cd7-1b0d-4277-a5fd-0379f1caa2fd" />
