# Arabic LLM Fine-Tuning (Qwen-2.5-7B)

This project demonstrates the local fine-tuning of a 7-Billion parameter Large Language Model (Qwen-2.5-7B) specifically for Arabic instruction-following tasks.

## 🛠️ Tech Stack & Tools
*   **Model:** Qwen-2.5-7B (4-bit quantized)
*   **Fine-Tuning Framework:** Unsloth (QLoRA)
*   **Dataset:** CIDAR (Culturally Relevant Instruction Dataset for Arabic)
*   **Hardware:** ASUS Prime RTX 5060 Ti 16GB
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
