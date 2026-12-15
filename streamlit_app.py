import streamlit as st
from inference import translate

st.set_page_config(
    page_title="English → isiXhosa Translator", page_icon="🌍", layout="centered"
)

st.title("🌍 English → isiXhosa Translator")

st.markdown(
    """
    Translate English sentences into isiXhosa using a
    fine-tuned Transformer translation model.
    """
)

st.divider()

with st.form("translation_form"):
    text_input = st.text_area(
        "Enter English text", placeholder="e.g. How are you today?", height=150
    )

    submitted = st.form_submit_button("Translate", use_container_width=True)

if submitted:
    if not text_input.strip():
        st.warning("Please enter some text.")

    else:
        with st.spinner("Translating..."):
            try:
                translation = translate(text_input)

                st.subheader("isiXhosa Translation")
                st.success(translation)

            except Exception as e:
                st.error(f"Translation failed: {e}")

st.divider()

st.caption("Powered by a fine-tuned Transformer model hosted on Hugging Face.")
