# Chatbot MVP

A beginner-friendly chatbot with a Python FastAPI backend, a Hugging Face model, and a single-page browser interface. The backend streams answers through a Pipecat pipeline. The frontend includes microphone dictation, read-aloud controls, dark/light themes, and voice preferences.

## Requirements

- Python 3.11 or newer
- A Hugging Face access token with permission to use an Inference Provider model
- A modern browser; Chrome or Edge is recommended for microphone dictation

## Setup on Windows PowerShell

Open PowerShell in the project folder (`D:\Chatbot`) and create a virtual environment if you do not already have one:

```powershell
py -m venv .venv
```

Activate it and install the project dependencies:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, allow it for this terminal session only, then activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Using `python -m pip` helps avoid Windows `pip.exe` launcher errors.

## Configure Hugging Face

Copy the example file once, if you do not already have a `.env` file:

```powershell
Copy-Item .env.example .env
```

Edit `.env` and set your own Hugging Face token. Keep the token private and do not commit `.env`.

```dotenv
HF_TOKEN=put_your_hugging_face_token_here
HF_MODEL=google/gemma-3-4b-it:fastest
```

`HF_MODEL` must be a chat-completion model available to your Hugging Face account through an enabled provider. You can change it to another compatible model. The app reads these values when the server starts; restart Uvicorn after changing `.env`.

## Run the app

From the project folder, with `.venv` active:

```powershell
uvicorn main:app --reload
```

Open **http://127.0.0.1:8000/** in your browser. Keep the terminal open while using the app. FastAPI's interactive API page is at **http://127.0.0.1:8000/docs**.

## Deploy online with Render

Render can host both the FastAPI API and `index.html` from this repository as one web service. The resulting `onrender.com` URL uses HTTPS, which also supports browser microphone permissions. See [Render's web service guide](https://render.com/docs/web-services).

### 1. Push the project to GitHub

Create a **private, empty** repository on GitHub. Do not initialize it with a README, license, or `.gitignore`. In PowerShell at the project folder, run:

```powershell
git init
git add .gitignore README.md requirements.txt main.py index.html .env.example
git commit -m "Initial chatbot MVP"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
git push -u origin main
```

Replace the GitHub URL with your repository's URL. `.env` is intentionally excluded by `.gitignore`; never add it or paste the token into GitHub.

### 2. Create the Render web service

1. Create or sign in to a Render account and connect your GitHub account.
2. In the Render dashboard select **New → Web Service**, then select the private chatbot repository.
3. Choose the `main` branch and Python runtime. Leave Root Directory blank because `main.py` is at the repository root.
4. Set **Build Command** to `pip install -r requirements.txt`.
5. Set **Start Command** to `uvicorn main:app --host 0.0.0.0 --port $PORT`.
6. Set the **Health Check Path** to `/health`.
7. Attach a persistent disk mounted at `/var/data` to retain uploaded files and chat history across restarts and deploys. Render otherwise uses an ephemeral filesystem; persistent disks are available for paid services and attach to one service instance. See [Render persistent disks](https://render.com/docs/disks).
8. Choose an instance plan and create the service. Render's [free web services](https://render.com/docs/free) can be used for demos, but they sleep after 15 minutes without traffic and may take about a minute to wake up. A free service does not provide the persistent disk needed for durable uploads/history.

Render requires the app to listen on `0.0.0.0` and the port in `$PORT`; the start command above does that. It also provides TLS for the deployed service URL.

### 3. Add the secrets and model setting

In the new Render service, open **Environment → Add Environment Variable** and add:

| Key | Value |
| --- | --- |
| `HF_TOKEN` | Your Hugging Face fine-grained token with **Make calls to Inference Providers** permission. |
| `HF_MODEL` | `google/gemma-3-4b-it:fastest` (or another model/provider that works with your account). |
| `HF_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` (Hugging Face feature extraction). |
| `DATA_DIR` | `/var/data` (under the attached persistent disk mount). |
| `CORS_ORIGINS` | The frontend origin if it is hosted separately; the bundled same-origin page needs no extra origin. |
| `PYTHON_VERSION` | `3.13.7` (matches the local environment used for this project). |

Enter the real token in Render's environment settings, **not** in the repository or this README. See [Render environment variables](https://render.com/docs/configure-environment-variables) and [Hugging Face Inference Providers authentication](https://huggingface.co/docs/inference-providers).

Save and deploy. If you later change these settings, redeploy the service so the app starts with the new values.

### 4. Verify the deployment

When Render reports that the deploy is live, open the service URL shown in the dashboard. Then check:

1. `<your-service-url>/health` returns `{"status":"ok"}`.
2. `<your-service-url>/` loads the chat page.
3. Send a prompt and confirm the answer streams into the page.
4. Open **Settings**, change theme and voice options, and reload to confirm preferences persist.
5. Allow microphone permission and test dictation on the HTTPS service URL.

### Public demo considerations

This MVP has no authentication or rate limiting. Anyone who can reach the deployed URL can call the chat endpoints using your Hugging Face token indirectly. Hugging Face Inference Providers use account credits and may require purchased credits for additional usage; check the [current pricing and billing details](https://huggingface.co/docs/inference-providers/en/pricing). For a public or widely shared site, add authentication and rate limiting before launch.

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/` | Serves the chatbot frontend. |
| `GET` | `/health` | Returns `{"status":"ok"}`. |
| `POST` | `/chat` | Returns a complete JSON response. |
| `POST` | `/chat/stream` | Streams text events for the web frontend using Server-Sent Events. |
| `GET` | `/knowledge` | Lists shared and current-IP uploaded documents. |
| `POST` | `/knowledge/upload` | Uploads and indexes supported documents (multipart field `files`). |
| `DELETE` | `/knowledge/{document_id}` | Deletes a document uploaded by this IP owner key. |
| `POST` | `/knowledge/reindex` | Refreshes documents bundled in `knowledge/`. |
| `POST` | `/chats` | Creates a saved conversation for this IP owner key. |
| `GET` | `/chats` | Lists recent saved conversations for this IP owner key. |
| `GET` | `/chats/{conversation_id}` | Loads a saved conversation for this IP owner key. |
| `DELETE` | `/chats/{conversation_id}` | Deletes one of this IP owner key's conversations. |

## Knowledge files and RAG

Use the paperclip button to upload `.txt`, `.md`, or text-based `.pdf` files (up to 5 MB each). Uploaded documents are scoped to the current IP-based owner key. The app extracts text, splits it into chunks, and creates embeddings using Hugging Face Inference Providers with `sentence-transformers/all-MiniLM-L6-v2`. SQLite stores the embeddings and file metadata. Search blends cosine similarity with BM25 keyword search; if the embedding provider is unavailable, retrieval falls back to BM25. Retrieved filenames appear below answers. Scanned/image-only PDFs need OCR first.

Bundled shared documents can also be placed in `knowledge/`; they are indexed at startup. `GET /knowledge` lists shared and current-owner documents. `POST /knowledge/reindex` refreshes bundled files. Uploads, embeddings, conversations, and a generated IP-hashing key are stored under `DATA_DIR` (defaults to `data/` locally; Git ignores this folder).

The regular chat request body is:

```json
{
  "message": "Hello"
}
```

The `/chat` response body is:

```json
{
  "response": "Hello! How can I help you?"
}
```

## Frontend voice and appearance

- Open **Settings** to choose Dark or Light theme, a voice profile, and whether read-aloud starts from the last reported position or from the beginning after stopping.
- Settings are saved in the current browser using local storage.
- The four voice profiles select from voices already offered by the browser or operating system. The actual voice names and quality vary by device; these are not bundled or hosted TTS models.
- Click the microphone icon to start recording, speak, then click it again to stop and immediately send the recognized transcript. The pulsing microphone shows recording is active. Dictation support varies by browser.
- Click an answer's speaker icon to read it aloud. The same blue icon stops it. Starting microphone dictation also stops read-aloud.
- Recent conversation history is saved on the server and grouped by an HMAC of the apparent client IP. The raw IP is not stored.

## Troubleshooting

- **401 or 403 from Hugging Face:** Check the token and confirm it has access to Inference Providers.
- **Model/provider error:** Choose a model supported by a provider enabled for your Hugging Face account.
- **Timeout or temporary provider error:** Try again later or choose another available model. Provider availability and response times can vary.
- **Microphone unavailable:** Allow microphone access in the browser. Try Chrome or Edge and open the app at `http://127.0.0.1:8000/` rather than opening `index.html` directly.
- **Python or pip launcher error:** Confirm `.venv` is active and run `python -m pip install -r requirements.txt` from the project folder.

SQLite stores uploaded-file metadata, document embeddings, and chat messages. There is no authentication: IP-based grouping is a convenience, not secure identity. People sharing an IP may share files and history, and a changed IP appears as a new owner. Behind a reverse proxy, forwarded-IP handling must only be enabled when the proxy is trusted; `X-Forwarded-For` can be spoofed. Do not use IP grouping as access control for confidential documents. On Render, set `DATA_DIR` under the mounted persistent disk or uploads and chat history will not survive restarts.
