import requests
import os
import json
import pandas as pd
import joblib


def create_embedding(text_list):
    r = requests.post(
        "http://localhost:11434/api/embed",
        json={
            "model": "bge-m3",
            "input": text_list
        }
    )

    # Check whether Ollama returned an error
    if r.status_code != 200:
        print("Ollama Error:", r.text)
        raise Exception("Ollama embedding request failed.")

    return r.json()["embeddings"]


jsons = os.listdir("jsons")

my_dicts = []
chunk_id = 0

# Process smaller batches instead of sending hundreds/thousands
# of chunks to Ollama at once.
BATCH_SIZE = 20

for json_file in jsons:

    with open(f"jsons/{json_file}", encoding="utf-8") as f:
        content = json.load(f)

    print(f"\nCreating Embeddings for {json_file}")

    chunks = content["chunks"]

    # Process chunks in batches
    for start in range(0, len(chunks), BATCH_SIZE):

        batch = chunks[start:start + BATCH_SIZE]

        print(
            f"  Processing chunks {start + 1} "
            f"to {min(start + BATCH_SIZE, len(chunks))} "
            f"of {len(chunks)}"
        )

        texts = [c["text"] for c in batch]

        embeddings = create_embedding(texts)

        for i, chunk in enumerate(batch):

            chunk["chunk_id"] = chunk_id
            chunk["embedding"] = embeddings[i]

            chunk_id += 1
            my_dicts.append(chunk)


df = pd.DataFrame.from_records(my_dicts)

# Save the embeddings
joblib.dump(df, "embeddings.joblib")

print("\n===================================")
print("Embedding generation completed!")
print("Total chunks:", len(my_dicts))
print("Saved as: embeddings.joblib")
print("===================================")