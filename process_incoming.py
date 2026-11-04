import pandas as pd 
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np 
import joblib 
import requests


def create_embedding(text_list):
    # https://github.com/ollama/ollama/blob/main/docs/api.md#generate-embeddings
    r = requests.post("http://localhost:11434/api/embed", json={
        "model": "bge-m3",
        "input": text_list
    })

    embedding = r.json()["embeddings"] 
    return embedding

def inference(prompt):
    r = requests.post("http://localhost:11434/api/generate", json={
        # "model": "deepseek-r1",
        "model": "llama3.2",
        "prompt": prompt,
        "stream": False
    })

    response = r.json()
    #print(response)
    return response

df = joblib.load('embeddings.joblib')


incoming_query = input("Ask a Question: ")
question_embedding = create_embedding([incoming_query])[0] 

similarities = cosine_similarity(np.vstack(df['embedding']), [question_embedding]).flatten()
top_results = 5
max_indx = similarities.argsort()[::-1][0:top_results]
new_df = df.loc[max_indx] 
# print(new_df[["title", "number", "text"]])

prompt = f'''You are an AI teaching assistant for the Sigma Web Development course.

Use ONLY the provided course video chunks to answer the user's question.

Your answer must follow this structure:

1. DIRECT ANSWER:
First, directly answer the user's question in a clear and simple way.
Explain the concept rather than only telling the user which video to watch.

2. WHERE TO LEARN IT:
After answering, tell the user where this topic is taught in the course.
Mention:
- Video title
- Video number
- Approximate timestamp
- What is explained in that section

IMPORTANT TIMESTAMP RULE:
The "start" and "end" values in the course chunks are given in SECONDS.
You MUST convert the seconds into a readable timestamp in HH:MM:SS format.
For example:
- 90 seconds = 00:01:30
- 1281.44 seconds = 00:21:21
- 3661 seconds = 01:01:01

Never write the raw decimal seconds as the timestamp.

Do not invent information, video names, timestamps, or concepts.
Use only information supported by the provided course chunks.

If the provided chunks do not contain enough information to answer the question, clearly say that the available course material does not contain enough information.

If the user asks something unrelated to the Sigma Web Development course, say:
"I can only answer questions related to the Sigma Web Development course."

Course video chunks:
{new_df[["title", "number", "start", "end", "text"]].to_json(orient="records")}

---------------------------------

User's question:
"{incoming_query}"
'''
with open("prompt.txt", "w") as f:
    f.write(prompt)

response = inference(prompt)["response"]
print(response)

with open("response.txt", "w") as f:
    f.write(response)
