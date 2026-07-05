python3 -m venv venv
source venv/bin/activate
pip install -r requirements_phi_pinecone.txt
python -m streamlit run app.py

### push to github 
cd /Users/sharmisthadas/ChatGPT_Pinecone_PhiData
cat .gitignore

git init

git status

git add .
git commit -m "Initial commit: Phi + Pinecone data analyst agent with observability metrics"

#### push it 
git remote add origin https://github.com/samdas1982/chatgpt_pinecone_phidata.git
git branch -M main
git push -u origin main

### Project content 
# Phi + Pinecone Data Analyst Agent

A Streamlit app that lets you upload a CSV or Excel file and ask natural-language questions about it. Under the hood, it embeds your data into a [Pinecone](https://www.pinecone.io/) vector index and uses a [Phidata](https://www.phidata.com/) agent powered by Google Gemini to retrieve relevant context and generate grounded, evidence-based answers.

## Features

- **CSV / Excel ingestion** — upload a file, and it's automatically cleaned, chunked, embedded, and stored in Pinecone
- **Semantic search over your data** — ask questions in plain English; the app retrieves the most relevant chunks via cosine similarity
- **Agentic answer generation** — a Phidata agent (Gemini 2.5 Flash) synthesizes retrieved context into a structured `## Answer` / `## Evidence` response
- **Live observability sidebar** — tracks uploads, queries, errors, and latency for the current session, plus Pinecone index stats (vector count, estimated size, namespaces)

## Tech Stack

| Component | Technology |
|---|---|
| UI | Streamlit |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`, 384-dim) |
| Vector store | Pinecone (serverless, AWS us-east-1) |
| Agent framework | Phidata |
| LLM | Google Gemini 2.5 Flash |
| Data handling | pandas, openpyxl |

## Setup

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/REPO_NAME.git
cd REPO_NAME
```

### 2. Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure API keys
Create a `.env` file in the project root:
```
GOOGLE_API_KEY=your_google_api_key_here
PINECONE_API_KEY=your_pinecone_api_key_here
```
- Get a Google API key at [Google AI Studio](https://aistudio.google.com/app/apikey)
- Get a Pinecone API key at [pinecone.io](https://www.pinecone.io/)

**Note:** `.env` is git-ignored and should never be committed.

### 5. Run the app
```bash
streamlit run app.py
```

## Usage

1. Upload a `.csv` or `.xlsx` file using the file uploader
2. Wait for the "File embedded and stored in Pinecone" confirmation
3. Type a question about your data in the input box and submit
4. View the structured answer, with supporting evidence pulled from your dataset

## How It Works

1. **Ingestion:** The uploaded file is loaded into a pandas DataFrame and cleaned (numeric coercion where possible, whitespace/newline cleanup otherwise).
2. **Chunking:** The cleaned data is flattened to CSV text and split into fixed-size character chunks.
3. **Embedding:** Each chunk is embedded using `all-MiniLM-L6-v2` and upserted into a Pinecone index.
4. **Retrieval:** User questions are embedded the same way; Pinecone returns the top-3 most similar chunks via cosine similarity.
5. **Generation:** Retrieved chunks are passed as context to a Phidata agent (Gemini 2.5 Flash), which generates a structured, evidence-backed answer.

## Known Limitations & Next Steps

This is an active learning project, and a few things are intentionally simplified for now:

- **Chunking is character-based, not row-aware** — chunks can split in the middle of a data row, which can hurt retrieval precision for row-specific questions. Row-aware or semantic chunking would improve this.
- **Best suited to lookup/thematic questions, not numeric aggregation** — since data is flattened to text before embedding, precise operations like sums or averages aren't reliably answerable this way. A text-to-pandas or text-to-SQL approach would handle that better.
- **Single file per session** — uploading a second file requires restarting the session; there's no current support for swapping datasets mid-session.
- **No per-user data isolation** — all uploaded data shares a single Pinecone index with no namespace separation, so this isn't yet suited for multi-user deployment.
- **Observability metrics are session-local** — the sidebar's uploads/queries/errors/latency counters reset on refresh and aren't persisted; a production version would emit these to a real observability platform (e.g., Datadog, OpenTelemetry) instead.
- **No upfront API key validation** — missing keys currently surface as a less-clear error later in execution rather than an immediate, friendly message.

## License

This project is for personal/educational use.
