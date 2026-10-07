# Chatbot Project Interview Prep

This document summarizes the current project and gives concise answers to likely interview questions. Use the answers as a starting point and explain the design in your own words.

## Project summary

This is a browser-based AI chatbot built with Python and FastAPI. The backend calls a Hugging Face Inference Provider through its OpenAI-compatible chat-completions endpoint. Pipecat manages the model pipeline and the FastAPI endpoint streams reply tokens to the browser using Server-Sent Events (SSE).

The frontend is a single HTML page with inline CSS and JavaScript. It supports streamed chat, saved conversations, message copy/edit actions, microphone dictation, browser read-aloud, theme and voice preferences, and local knowledge-file uploads. The backend stores chat history and document data in SQLite. For retrieval-augmented generation (RAG), uploaded `.txt`, `.md`, and text-based `.pdf` files are extracted, split into overlapping chunks, and searched with a combination of embeddings and BM25 keyword scores.

## Architecture at a glance

```text
Browser (index.html)
  ├─ POST /chat/stream ──> FastAPI ──> Pipecat ──> Hugging Face model
  │                            └──────> RAG retrieval from SQLite
  ├─ /chats and /knowledge ──> FastAPI ──> chat_store.py / local_rag.py
  └─ GET /background.png ────> FastAPI serves the local background image

SQLite: conversations, messages, document metadata, text chunks, embeddings
Files: uploaded documents under data/uploads; bundled documents under knowledge/
Secrets/settings: .env (never commit real API tokens)
```

## Interview questions and sample answers

### 1. What problem does this project solve?

It provides a simple chat interface backed by a hosted language model. It can also answer questions using documents supplied by the user, while saving conversations for later visits.

### 2. Why did you choose FastAPI?

FastAPI is a lightweight Python framework with clear route definitions, request validation through Pydantic, automatic API documentation, and support for asynchronous endpoints and streaming responses.

### 3. What happens when a user sends a chat message?

The browser posts the message and conversation ID to `/chat/stream`. The backend identifies the conversation owner, saves the user message, searches relevant document chunks, builds the model context, and runs the Pipecat LLM pipeline. Generated tokens are sent to the browser as SSE events and displayed as they arrive.

### 4. What is Server-Sent Events (SSE), and why use it here?

SSE is a one-way stream from the server to the browser over an HTTP response. It fits this chatbot because the browser sends one request and then receives text updates as the model generates them. The frontend reads the response body and processes each `data:` event.

### 5. What role does Pipecat play?

Pipecat provides the LLM pipeline and event handling used for streamed generation. A small custom frame processor forwards text frames into an async queue, which the FastAPI response generator turns into SSE events.

### 6. How does the project connect to Hugging Face?

The Hugging Face token is loaded from the environment. Pipecat's OpenAI-compatible LLM service points at Hugging Face's router URL, and the model name comes from `HF_MODEL`. This keeps provider credentials out of source code and lets the model be changed through configuration.

### 7. How is the API key kept out of source code?

The project uses `python-dotenv` to load `.env` during local development. The token is read from `HF_TOKEN`; `.env` should remain private and excluded from version control. A hosted deployment should set the same value through its secret or environment-variable settings.

### 8. What is RAG?

Retrieval-augmented generation first retrieves relevant content from a knowledge collection, then adds that content to the prompt sent to the language model. The model can use those excerpts when composing its answer instead of relying only on its pretrained knowledge.

### 9. How are uploaded files processed?

The backend accepts `.txt`, `.md`, and `.pdf` files up to the configured size limit. It extracts readable text, splits it into chunks with overlap, requests embeddings when available, and stores the text, vectors, and document metadata. Scanned PDFs need OCR because this project extracts embedded text rather than recognizing page images.

### 10. How does document search work?

The app combines cosine similarity over normalized sentence embeddings with BM25-style keyword scoring. The semantic score helps match related wording; the keyword score helps match exact terms. When embeddings are unavailable, retrieval falls back to keyword search.

### 11. Why split documents into overlapping chunks?

The model has a limited context window, so sending an entire large file is inefficient. Smaller chunks focus retrieval on relevant passages. Overlap helps retain context when an important sentence crosses a chunk boundary.

### 12. Why use SQLite?

SQLite is included with Python, needs no separate database server, and is adequate for a small MVP. It stores conversations, messages, document metadata, chunks, and embeddings in one local database file. A larger multi-user deployment may need a managed database and vector-search service.

### 13. How is chat history associated with a visitor?

The backend derives an owner key from the client's IP address using an HMAC hash and a local or configured secret. It uses that key to scope conversations and uploaded documents. This is a convenience for an MVP, not authentication: shared IPs can share data, IPs can change, and proxy headers are only safe when trusted.

### 14. How does editing an earlier user message work?

The browser submits the edited message ID and replacement text. The backend verifies that the message belongs to the visitor's conversation, updates it, and removes later turns so the model does not receive answers based on the old text. It then generates the revised answer from the edited point in the conversation.

### 15. How does stopping a response work?

The browser uses an `AbortController` to cancel the streaming fetch. The server generator catches request cancellation through its cleanup path and cancels the Pipecat worker task. If text was already generated, the partial response is saved and remains visible.

### 16. How are API failures handled?

The backend checks provider responses and logs useful details on the server. The chat endpoint returns HTTP errors for configuration, timeout, and provider failures. In streaming mode, errors are sent as SSE events so the frontend can show a readable message. Credentials should never be written to logs.

### 17. Why enable CORS?

CORS allows a browser frontend hosted on an approved origin to call the API. The configured origins come from `CORS_ORIGINS`; deployments should set this to the actual frontend origins instead of allowing every origin unnecessarily.

### 18. What do the microphone and speaker buttons use?

Microphone dictation uses the browser's Web Speech Recognition API where available. Read-aloud uses the browser's Speech Synthesis API and the operating system's available voices. Browser support and voice availability vary by device.

### 19. What limitations would you address before production?

IP-based ownership is not secure authentication, local SQLite and file storage need persistent hosting volumes, and hosted embedding/model APIs have latency, availability, and quota limits. I would add real user authentication, stronger upload scanning and limits, request rate limits, observability, backups, and production-grade persistent storage before handling sensitive or high-volume use.

### 20. What would you improve next?

I would add automated backend and browser tests, user accounts, per-user document permissions, configurable retrieval thresholds, source quality evaluation, and a deployment setup with persistent storage and monitoring. I would also measure retrieval quality on a set of representative questions before tuning the hybrid scoring weights.

## Useful routes to remember

| Route | Purpose |
| --- | --- |
| `GET /` | Serves the chatbot page |
| `GET /health` | Basic health response |
| `POST /chat` | Non-streaming chat endpoint |
| `POST /chat/stream` | Streaming chat and RAG endpoint |
| `POST /chats` | Creates a saved conversation |
| `GET /chats` | Lists visitor conversations |
| `GET /chats/{id}` | Loads a conversation and its messages |
| `POST /knowledge/upload` | Uploads and indexes knowledge files |
| `GET /knowledge` | Lists available knowledge files |

## Short interview introduction

“I built a Python FastAPI chatbot with a browser-based interface. It streams responses from a Hugging Face model through Pipecat, saves chat history in SQLite, and supports RAG over uploaded text and PDF files using hybrid semantic and keyword search. I also added browser voice controls, message copy/edit actions, and request cancellation. The current version is an MVP, so IP-based visitor grouping is not treated as secure authentication.”
