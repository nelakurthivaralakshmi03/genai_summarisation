import os
import tempfile
import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import PromptTemplate
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains.summarize import load_summarize_chain

# -------------------- API KEY SETUP --------------------
load_dotenv("apikey.env")   # 👈 your env file
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    st.error("🚨 GEMINI_API_KEY not found. Please add it to apikey.env")
    st.stop()

# -------------------- SUMMARIZER FUNCTION --------------------
def summarize_pdf(pdf_file_path, custom_prompt_text, tone_choice, language_choice):
    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash-latest",
        temperature=0.3,
        google_api_key=api_key
    )

    loader = PyPDFLoader(pdf_file_path)
    docs_chunks = loader.load_and_split(
        text_splitter=RecursiveCharacterTextSplitter(chunk_size=20000, chunk_overlap=1000)
    )

    # Prompt template with tone and language
    prompt_template = f"""
    You are an expert summarizer.
    Please summarize the following text in a {tone_choice} tone and in {language_choice} language.
    {custom_prompt_text}

    {{text}}

    Summary:
    """
    prompt = PromptTemplate.from_template(prompt_template)

    chain = load_summarize_chain(llm, chain_type="stuff", prompt=prompt)
    result = chain.invoke({"input_documents": docs_chunks})
    return result['output_text']

# -------------------- STREAMLIT APP --------------------
def main():
    st.set_page_config(page_title="Gemini PDF Summarizer", page_icon="✨", layout="wide")

    st.markdown("<h1 style='text-align:center;'>📑 PDF Summarizer</h1>", unsafe_allow_html=True)

    uploaded_file = st.file_uploader("📂 Upload PDF", type="pdf")

    if uploaded_file:
        # Save file temporarily
        temp_dir = tempfile.mkdtemp()
        temp_file_path = os.path.join(temp_dir, uploaded_file.name)
        with open(temp_file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        st.success(f"✅ Uploaded: `{uploaded_file.name}`")

        # Take prompt from user
        custom_prompt = st.text_area(
            "💡 Enter your custom instructions",
            placeholder="e.g. Summarize in 5 bullet points for non-technical readers."
        )

        # Tone selection
        tone_choice = st.selectbox(
            "🎭 Select summary tone",
            ["simple", "professional", "detailed", "casual"],
            index=1
        )

        # Language selection
        language_choice = st.selectbox(
            "🌐 Select language",
            ["English", "Telugu", "Hindi", "Spanish", "French", "German"],
            index=0
        )

        if st.button("✨ Generate Summary"):
            if not custom_prompt:
                st.warning("⚠️ Please enter a prompt.")
            else:
                with st.spinner("🤖 Gemini is summarizing..."):
                    try:
                        summary = summarize_pdf(temp_file_path, custom_prompt, tone_choice, language_choice)
                        st.markdown("### ✅ Your Summary")
                        st.markdown(
                            f"<div style='background:#000000;padding:15px;border-left:5px solid #1a73e8;border-radius:8px;'>{summary}</div>",
                            unsafe_allow_html=True
                        )
                    except Exception as e:
                        st.error(f"❌ Error: {e}")

if __name__ == "__main__":
    main()
