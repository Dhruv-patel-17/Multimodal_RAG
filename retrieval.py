import streamlit as st
from transformers import BartForConditionalGeneration, BartTokenizer
import torch
import random
import re

# ======================================================
# LOAD MODEL
# ======================================================
@st.cache_resource(show_spinner=False)
def load_model():
    tokenizer = BartTokenizer.from_pretrained("facebook/bart-large-cnn")
    model = BartForConditionalGeneration.from_pretrained("facebook/bart-large-cnn")
    return tokenizer, model

tokenizer, model = load_model()


# ======================================================
# CLEANING FUNCTIONS
# ======================================================
def normalize(text):
    return re.sub(r'\W+', ' ', text.lower()).strip()

def is_valid_review(text):
    # Remove junk reviews
    if len(text) < 20:
        return False
    if len(text.split()) < 4:
        return False
    if re.search(r'(.)\1{5,}', text):  # repeated chars
        return False
    return True


# ======================================================
# MAIN FUNCTION
# ======================================================
def generate_summary(reviews):

    # basic safety
    if not reviews or len(reviews) < 2:
        return "Not enough reviews to summarize."

    # ------------------------------
    # SIMPLE CLEAN (no aggressive filtering ❌)
    # ------------------------------
    clean_reviews = [str(r).strip() for r in reviews if str(r).strip()]

    # take only first 5–10 reviews (your UI already shows 5)
    clean_reviews = clean_reviews[:20]

    # ------------------------------
    # MAKE PARAGRAPH (IMPORTANT)
    # ------------------------------
    text = (
    "Read all the following customer reviews and write ONE combined summary. "
    "Do not copy any sentence. Focus on overall opinion, including positives and negatives.\n\n"
    )
    text += " ".join(clean_reviews)

    # ------------------------------
    # TOKENIZE
    # ------------------------------
    inputs = tokenizer(
        text,
        return_tensors="pt",
        max_length=1024,
        truncation=True
    )

    # ------------------------------
    # GENERATE (simple + stable)
    # ------------------------------
    summary_ids = model.generate(
        inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
    
        num_beams=5,
        no_repeat_ngram_size=4,
    
        # 🔥 KEY ADDITIONS
        repetition_penalty=1.5,
        length_penalty=2.2,
    
        min_length=60,
        max_length=120,
        early_stopping=True
    )

    summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)

    return summary.strip()