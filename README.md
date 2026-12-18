#  RAG-Based AI Teaching Assistant

A GenAI-powered learning assistant that answers questions about lecture videos. It uses Whisper ASR to transcribe the lectures and Retrieval-Augmented Generation (RAG) to give a local LLM the most relevant parts of the transcript, so it can give context-aware answers and point to the video and timestamp where each topic is taught.
The current version uses 18 videos on tutorial courses of HTML and CSS.

##  Overview
This system helps students quickly find answers in long educational videos by:
- Converting speech to text using Whisper ASR (the Hindi lectures are translated into English)
- Chunking transcripts into ~45-second pieces with metadata (video number, title) and timestamps
- Generating embeddings for semantic search using the bge-m3 model
- Retrieving the 5 most relevant chunks using cosine similarity
- Passing those chunks to a local LLM (llama3.2 via Ollama), which answers the question and points to the   video and timestamp

##  Key Features
-  Semantic search over lecture transcripts powered by embeddings
-  Answers point to the video number and approximate timestamp where the topic is taught
-  Top-5 contextual retrieval gives the LLM only the most relevant parts of the course
-  The prompt tells the LLM to answer only from the course material and to say when the material does not    cover a question, which reduces hallucinations
-  Works with Hindi lectures (Whisper translates them into English)
-  Runs fully on your own computer with Ollama, with no paid API needed

##  Tech Stack
- **Whisper ASR** — Speech-to-Text
- **Ollama** — runs the models locally (`bge-m3` for embeddings, `llama3.2` for answers)
- **pandas, NumPy, scikit-learn** — storing embeddings and cosine-similarity search
- **ffmpeg** — video to audio conversion
- **Python** — Core development

##  Architecture
Video ➝ MP3 (ffmpeg) ➝ Transcript (Whisper) ➝ Chunking ➝ Embeddings (bge-m3) ➝ Saved embeddings (joblib) ➝ Cosine-similarity retrieval ➝ LLM response (llama3.2)

##  Use Cases
- Context-aware question answering about course topics
- Finding which video and timestamp covers a topic, for quick revision
- A study aid for learners working through long video courses

##  About
This project was developed as part of my AI/ML learning journey in GenAI and real-world educational applications.

**Developed by:** Honey Solanki
  
