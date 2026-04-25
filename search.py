import faiss
import torch
import pickle
import numpy as np
from PIL import Image
import open_clip
import os
import pandas as pd
import glob


STORE_DIR = "store"
IMAGE_FOLDER = "images"
DATA_DIR = "data"

device = "cuda" if torch.cuda.is_available() else "cpu"


# LOAD INDEX
index = faiss.read_index(f"{STORE_DIR}/index.faiss")
ids = pickle.load(open(f"{STORE_DIR}/ids.pkl","rb"))


# LOAD DATA
df = pd.read_csv(f"{DATA_DIR}/data.csv").fillna("")

# FAST LOOKUP
asin_to_row = {row["parent_asin"]: row for _,row in df.iterrows()}


# LOAD CLIP MODEL
model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32", pretrained="openai"
)

model = model.to(device)
model.eval()

tokenizer = open_clip.get_tokenizer("ViT-B-32")


# NORMALIZATION
def normalize(v):
    return v / np.linalg.norm(v)


# TEXT EMBEDDING
def encode_text(text):

    tokens = tokenizer([text]).to(device)

    with torch.no_grad():
        vec = model.encode_text(tokens)

    vec = vec[0].cpu().numpy()

    return normalize(vec)


# IMAGE EMBEDDING
def encode_image(image):

    if isinstance(image,str):
        image = Image.open(image).convert("RGB")

    img = preprocess(image).unsqueeze(0).to(device)

    with torch.no_grad():
        vec = model.encode_image(img)

    vec = vec[0].cpu().numpy()

    return normalize(vec)


# QUERY VECTOR
def build_query_vector(text=None,image=None):

    if text and image:

        t = encode_text(text)
        i = encode_image(image)

        vec = (t + i)/2

    elif text:

        vec = encode_text(text)

    elif image:

        vec = encode_image(image)

    else:

        raise ValueError("Provide text or image")

    return normalize(vec)


# GET ALL PRODUCT IMAGES
def get_product_images(asin):

    images = glob.glob(f"{IMAGE_FOLDER}/{asin}_*.jpg")

    return images


# SEARCH FUNCTION
def search(query_text=None, query_image=None, top_k=5):

    qvec = build_query_vector(query_text,query_image)

    D,I = index.search(np.array([qvec]).astype("float32"), top_k)

    results = []

    for idx,score in zip(I[0],D[0]):

        asin = ids[idx]

        if asin not in asin_to_row:
            continue

        row = asin_to_row[asin].to_dict()

        row["score"] = float(score)

        # GET ALL IMAGES
        row["images"] = get_product_images(asin)

        results.append(row)

    return results


if __name__ == "__main__":

    res = search(query_text="Egg Container", top_k=3)

    for r in res:

        print("\nTITLE:", r["title"])
        print("SCORE:", r["score"])
        print("RATING:", r.get("average_rating"))

        images = r.get("images", [])

        if images:
            for img in images:
                if os.path.exists(img):
                    Image.open(img).show()
        else:
            print("No images found")