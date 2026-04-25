import os
import faiss
import torch
import pickle
import numpy as np
import pandas as pd
from PIL import Image
import open_clip
from tqdm import tqdm
from collections import defaultdict


IMAGE_FOLDER = "images"
CSV_PATH = "data/data.csv"
SAVE_DIR = "store"

os.makedirs(SAVE_DIR, exist_ok=True)


# LOAD DATA
df = pd.read_csv(CSV_PATH)
df = df.fillna("")


needed_cols = [
    "parent_asin",
    "title",
    "brand",
    "store",
    "description",
    "features",
    "categories",
]

df = df[[c for c in needed_cols if c in df.columns]]


# FAST LOOKUP
asin_to_row = {row["parent_asin"]: row for _, row in df.iterrows()}
valid_asins = set(asin_to_row.keys())


# GROUP IMAGES BY PRODUCT
product_images = defaultdict(list)

for file in os.listdir(IMAGE_FOLDER):

    if not file.lower().endswith((".jpg",".jpeg",".png")):
        continue

    asin = file.split("_")[0]

    if asin in valid_asins:
        product_images[asin].append(os.path.join(IMAGE_FOLDER,file))


# LOAD CLIP MODEL
device = "cuda" if torch.cuda.is_available() else "cpu"

model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32", pretrained="openai"
)

model = model.to(device)
model.eval()

tokenizer = open_clip.get_tokenizer("ViT-B-32")


vectors = []
ids = []


def build_text(row):

    return " ".join([
        str(row.get("title","")),
        str(row.get("brand","")),
        str(row.get("categories","")),
        str(row.get("features","")),
        str(row.get("description",""))
    ])


for asin, img_paths in tqdm(product_images.items()):

    row = asin_to_row[asin]

    image_embeddings = []

    for path in img_paths:

        try:
            img = Image.open(path).convert("RGB")
            img = preprocess(img).unsqueeze(0).to(device)

            with torch.no_grad():
                vec = model.encode_image(img)

            image_embeddings.append(vec.cpu().numpy())

        except:
            continue


    if len(image_embeddings) == 0:
        continue


    image_embeddings = np.vstack(image_embeddings)

    # average all images
    img_vec = np.mean(image_embeddings, axis=0)


    # text embedding
    text = build_text(row)
    tokens = tokenizer([text]).to(device)

    with torch.no_grad():
        txt_vec = model.encode_text(tokens)

    txt_vec = txt_vec.cpu().numpy()[0]


    # combine image + text
    combined = (img_vec + txt_vec) / 2


    # normalize
    combined = combined / np.linalg.norm(combined)


    vectors.append(combined)
    ids.append(asin)


vectors = np.vstack(vectors).astype("float32")


# BUILD FAISS INDEX
index = faiss.IndexFlatIP(vectors.shape[1])
index.add(vectors)


# SAVE
faiss.write_index(index, f"{SAVE_DIR}/index.faiss")
pickle.dump(ids, open(f"{SAVE_DIR}/ids.pkl","wb"))


print("✅ INDEX BUILT SUCCESSFULLY")
print("Total products indexed:", len(ids))