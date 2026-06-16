# Multimodal Product Search 

[![Python](https://img.shields.io/badge/Python-3.10-blue)](https://github.com/Dhruv-patel-17/Multimodal_RAG) [![Multimodal RAG](https://img.shields.io/badge/-Multimodal_RAG-orange)](https://github.com/Dhruv-patel-17/Multimodal_RAG) [![OpenCLIP](https://img.shields.io/badge/-OpenCLIP-purple)](https://github.com/mlfoundations/open_clip) [![FAISS](https://img.shields.io/badge/-FAISS-green)](https://github.com/facebookresearch/faiss) [![Frontend](https://img.shields.io/badge/Frontend-Streamlit-red)](https://streamlit.io/)

## Web Application:

<img width="800" alt="image" src="Demo.gif">

## Introduction:

This project is a **Multimodal Product Search Engine** built using a Retrieval-Augmented approach. It allows users to search a product catalog using **text, an image, or both together**, by encoding products and queries into a shared embedding space with **OpenCLIP**. Alongside search, it uses a transformer-based summarization model (**BART**) to read through a product's customer reviews and generate a single concise summary, helping users quickly judge product quality without scrolling through hundreds of reviews. The entire experience is wrapped in an interactive **Streamlit** web app with search history and a wishlist.

## Description:

This dataset is [Amazon-Reviews-2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023) from Hugging Face, collected by the McAuley Lab at UC San Diego, a large-scale Amazon product review collection spanning 33 product categories with over 571 million reviews and 48 million unique items. For each category, the dataset is provided as two separate files — a **User Reviews** file and an **Item Metadata** file — which were joined on the `parent_asin` field to produce one unified record per product containing both its metadata (title, brand, store, description, features, categories, price, and product images) and its customer reviews (ratings, review text, helpfulness votes, and verified purchase status). For this project, two categories were selected — **Appliances** (~94.3K items, ~2.1M ratings) and **Amazon Fashion** (~825.9K items, ~2.5M ratings) — and after performing the review-metadata join independently for each, both datasets were concatenated into a single unified product catalog combining utility-driven home appliances and style-driven fashion products, which serves as the corpus for multimodal search indexing and AI-powered review summarization.

## Problem Statement:

E-commerce catalogs combine images, text metadata, and large volumes of unstructured customer reviews, but most search systems only match on keywords and ignore visual similarity. Shoppers often struggle to describe what they want in words alone, and even after finding a product, reading through dozens or hundreds of reviews to judge its quality is time-consuming. There is a need for a system that can retrieve products using **either text or image queries (or a combination of both)** by understanding their semantic and visual meaning, and that can **automatically summarize customer reviews** so users can make faster, more informed purchase decisions.

### Data Ingestion and Preprocessing:

The pipeline begins with a product catalog stored in `data/data.csv`, containing fields such as `parent_asin`, `title`, `brand`, `store`, `description`, `features`, `categories`, `average_rating`, and `full_review`. Missing values are filled, only the relevant columns are kept, and a fast lookup table is built so each product's metadata can be retrieved instantly by its ASIN. Product images stored in an `images/` folder are grouped by ASIN so that all photos belonging to the same product are linked together.

### Multimodal Embedding Generation (OpenCLIP):

Each product is converted into a single embedding using the **OpenCLIP ViT-B-32** model. All images for a product are encoded with CLIP's image encoder and averaged into one image vector. A combined text string (title, brand, categories, features, description) is encoded with CLIP's text encoder. The image vector and text vector are then **averaged and normalized** to produce one fused multimodal embedding per product, capturing both visual appearance and textual meaning.

### Vector Index Construction (FAISS):

All fused product embeddings are stacked and added to a **FAISS `IndexFlatIP`** index, which performs fast inner-product (cosine similarity) search. The resulting index (`index.faiss`) and the corresponding list of product IDs (`ids.pkl`) are saved to the `store/` directory so they can be reused without rebuilding.

### User Query Processing:

When a user enters a text query, uploads an image, or provides both, the same CLIP model encodes the input(s) into the shared embedding space. If both text and image are given, their embeddings are averaged into a single query vector and re-normalized, allowing the system to understand combined intent such as "find something that looks like this, but in blue."

### Semantic Retrieval:

The query vector is compared against the FAISS index using inner-product similarity search to retrieve the **top-k most relevant products**. Each result is mapped back to its full product metadata (title, brand, rating, etc.) and its associated images, then returned with a similarity score.

### Review Summarization (BART):

For any retrieved product, the user can request a review summary. Raw reviews are cleaned and filtered (removing very short or junk entries), a sample of up to 30 reviews is taken, and the text is fed into **`facebook/bart-large-cnn`** with tuned generation settings (beam search, repetition penalty, length penalty) to produce one coherent paragraph summarizing the overall customer sentiment, including both positives and negatives.

### Output:

The final results — product cards with images, brand, rating, an AI-generated review summary, and the top individual reviews — are displayed in a responsive grid through the **Streamlit interface**. Users can revisit recent searches from a history sidebar and add favorite products to a wishlist.

## Installation

- Clone this repository and install the requirements:

```
git clone https://github.com/Dhruv-patel-17/Multimodal_RAG
cd Multimodal_RAG
pip install -r requirements.txt
pip install transformers
```

- Add your product catalog to `data/data.csv` and product images to an `images/` folder (named `<parent_asin>_<n>.jpg`).

- Build the multimodal FAISS index:

```
python build_index.py
```

- Run the app:

```
streamlit run app.py
```

Suggestions for improvement are whole-heartedly welcome

