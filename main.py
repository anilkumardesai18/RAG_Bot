import asyncio
import json
import logging
import os
from pathlib import Path
from uuid import uuid4

import requests
from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, Field
from chat_store import (
    DATA_DIR,
    GLOBAL_OWNER,
    UPLOAD_DIR,
    client_owner_key,
    create_conversation,
    delete_conversation,
    edit_user_message,
    get_messages,
    initialize_store,
    list_conversations,
    recent_messages,
    require_conversation,
    save_message,
)
from local_rag import KNOWLEDGE_DIR, SUPPORTED_SUFFIXES, build_prompt, delete_document, index_document, index_local_documents, list_documents, retrieve
from pipecat.frames.frames import (
    ErrorFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    TextFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.workers.runner import WorkerRunner


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "nvidia").strip().lower()
HF_TOKEN = os.getenv("HF_TOKEN")
PROVIDER_CONFIG = {
    "nvidia": {
        "base_url": os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"),
        "api_key": os.getenv("NVIDIA_API_KEY"),
        "model": os.getenv("NVIDIA_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b"),
    },
    "huggingface": {
        "base_url": "https://router.huggingface.co/v1",
        "api_key": HF_TOKEN,
        "model": os.getenv("HF_MODEL", "google/gemma-3-4b-it:fastest"),
    },
    "ollama": {
        "base_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
        "api_key": "ollama",
        "model": os.getenv("OLLAMA_MODEL", "falcon:7b-instruct"),
    },
}
if LLM_PROVIDER not in PROVIDER_CONFIG:
    raise RuntimeError("LLM_PROVIDER must be nvidia, huggingface, or ollama.")
LLM_BASE_URL = PROVIDER_CONFIG[LLM_PROVIDER]["base_url"].rstrip("/")
LLM_API_URL = f"{LLM_BASE_URL}/chat/completions"
LLM_API_KEY = PROVIDER_CONFIG[LLM_PROVIDER]["api_key"]
LLM_MODEL = PROVIDER_CONFIG[LLM_PROVIDER]["model"]
NVIDIA_ENABLE_THINKING = os.getenv("NVIDIA_ENABLE_THINKING", "false").lower() == "true"
NVIDIA_MAX_TOKENS = int(os.getenv("NVIDIA_MAX_TOKENS", "2048"))
# Hosted embeddings are optional and disabled by default for the free local setup.
RAG_EMBEDDING_TOKEN = HF_TOKEN if os.getenv("RAG_USE_HF_EMBEDDINGS", "false").lower() == "true" else None
# Hosted models may have cold starts or trial-service delays.
LLM_TIMEOUT = (10, 180)  # (connect timeout, response timeout), in seconds
STREAM_RESPONSE_TIMEOUT = 180  # seconds without any streamed token before returning an error
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_UPLOAD_FILES = 4

app = FastAPI(title="Beginner AI Chatbot")

cors_origins = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "http://127.0.0.1:8000,http://localhost:8000").split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    chat_id: str | None = None
    edit_message_id: int | None = None


class ChatResponse(BaseModel):
    response: str


class StreamOutput(FrameProcessor):
    """Send generated text chunks from Pipecat to the HTTP streaming response."""

    def __init__(self, output_queue: asyncio.Queue):
        super().__init__()
        self.output_queue = output_queue

    async def process_frame(self, frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, TextFrame) and frame.text:
            await self.output_queue.put(("token", frame.text))
        elif isinstance(frame, ErrorFrame):
            await self.output_queue.put(("error", "The model provider failed. Check the FastAPI terminal for details, then try again."))
        elif isinstance(frame, LLMFullResponseEndFrame):
            await self.output_queue.put(("done", None))
        await self.push_frame(frame, direction)


@app.on_event("startup")
def startup():
    initialize_store()
    index_local_documents(RAG_EMBEDDING_TOKEN)
    logger.info("Persistent data directory: %s", DATA_DIR)


@app.get("/", include_in_schema=False)
def home():
    page = Path(__file__).with_name("index.html")
    return FileResponse(page)


@app.get("/background.png", include_in_schema=False)
def background_image():
    image = Path(__file__).with_name("Futuristic Neon Wave Interface Background.png")
    return FileResponse(image, media_type="image/png")


@app.get("/bot-logo.png", include_in_schema=False)
def bot_logo_image():
    image = Path(__file__).with_name("chatbot-logo.png")
    if image.is_file():
        return FileResponse(image, media_type="image/png")
    fallback_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
        '<defs><linearGradient id="g"><stop stop-color="#19c7ff"/><stop offset="1" stop-color="#a43cff"/></linearGradient></defs>'
        '<rect width="64" height="64" rx="16" fill="#09133a"/>'
        '<path d="M14 25a18 18 0 0 1 36 0v10a18 18 0 0 1-18 18H19l-8 6 3-13z" fill="none" stroke="url(#g)" stroke-width="4" stroke-linejoin="round"/>'
        '<path d="M31 15c-8 0-11 7-8 12-5 4-3 12 3 13 0 6 9 8 12 3V20c0-3-3-5-7-5zM38 23l7-5m-7 13 10-1m-10 7 7 6" fill="none" stroke="url(#g)" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>'
        '<circle cx="46" cy="18" r="2.5" fill="#df62ff"/><circle cx="48" cy="30" r="2.5" fill="#df62ff"/><circle cx="45" cy="42" r="2.5" fill="#df62ff"/>'
        '</svg>'
    )
    return Response(content=fallback_svg, media_type="image/svg+xml")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/knowledge")
def knowledge_status(request: Request):
    documents = list_documents(client_owner_key(request))
    return {"document_count": len(documents), "documents": documents}


@app.post("/knowledge/reindex")
def reindex_knowledge():
    index_local_documents(RAG_EMBEDDING_TOKEN)
    return {"status": "ok", "documents": list_documents(GLOBAL_OWNER)}


@app.post("/knowledge/upload")
async def upload_knowledge(request: Request, files: list[UploadFile] = File(...)):
    if not files or len(files) > MAX_UPLOAD_FILES:
        raise HTTPException(status_code=400, detail=f"Upload between 1 and {MAX_UPLOAD_FILES} files at a time.")
    owner_key = client_owner_key(request)
    owner_dir = UPLOAD_DIR / owner_key
    owner_dir.mkdir(parents=True, exist_ok=True)
    added = []
    for upload in files:
        original_name = Path(upload.filename or "").name
        suffix = Path(original_name).suffix.lower()
        if suffix not in SUPPORTED_SUFFIXES:
            raise HTTPException(status_code=400, detail=f"{original_name or 'File'}: use a .txt, .md, or .pdf file.")
        contents = await upload.read(MAX_UPLOAD_BYTES + 1)
        if len(contents) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail=f"{original_name} is larger than 5 MB.")
        stored_path = owner_dir / f"{uuid4().hex}{suffix}"
        stored_path.write_bytes(contents)
        try:
            indexed = await asyncio.to_thread(
                index_document,
                stored_path,
                owner_key,
                str(stored_path.resolve()),
                original_name,
                RAG_EMBEDDING_TOKEN,
            )
            added.append(indexed)
        except Exception as error:
            stored_path.unlink(missing_ok=True)
            logger.exception("Could not index uploaded file %s", original_name)
            raise HTTPException(status_code=400, detail=f"Could not read {original_name}: {error}") from error
        finally:
            await upload.close()
    return {"uploaded": added, "documents": list_documents(owner_key)}


@app.delete("/knowledge/{document_id}")
def remove_knowledge(document_id: str, request: Request):
    path = delete_document(client_owner_key(request), document_id)
    if path is None:
        raise HTTPException(status_code=404, detail="Uploaded document not found for this client IP.")
    try:
        if path.resolve().is_relative_to(UPLOAD_DIR.resolve()):
            path.unlink(missing_ok=True)
    except OSError:
        logger.exception("Could not remove uploaded file %s", path.name)
    return {"status": "deleted"}


@app.post("/chats")
def new_conversation(request: Request):
    return create_conversation(client_owner_key(request))


@app.get("/chats")
def conversation_list(request: Request):
    return {"chats": list_conversations(client_owner_key(request))}


@app.get("/chats/{conversation_id}")
def conversation_detail(conversation_id: str, request: Request):
    return {"id": conversation_id, "messages": get_messages(client_owner_key(request), conversation_id)}


@app.delete("/chats/{conversation_id}")
def remove_conversation(conversation_id: str, request: Request):
    delete_conversation(client_owner_key(request), conversation_id)
    return {"status": "deleted"}


@app.post("/chat", response_model=ChatResponse)
def chat(chat_request: ChatRequest, http_request: Request):
    if not LLM_API_KEY:
        logger.error("The API token is not configured for provider %s", LLM_PROVIDER)
        raise HTTPException(
            status_code=500,
            detail="The chatbot is missing its API token configuration.",
        )

    headers = {
        "Authorization": f"Bearer {LLM_API_KEY}",
        "Content-Type": "application/json",
    }
    owner_key = client_owner_key(http_request)
    conversation_id = require_conversation(owner_key, chat_request.chat_id) if chat_request.chat_id else None
    history = recent_messages(owner_key, conversation_id) if conversation_id else []
    matches = retrieve(chat_request.message, owner_key, RAG_EMBEDDING_TOKEN)
    if matches:
        logger.info("Retrieved %d local document chunks for chat", len(matches))
    payload = {
        "model": LLM_MODEL,
        "messages": history + [{"role": "user", "content": build_prompt(chat_request.message, matches)}],
    }
    if LLM_PROVIDER == "nvidia":
        payload.update(
            {
                "temperature": 0.2,
                "top_p": 0.95,
                "max_tokens": NVIDIA_MAX_TOKENS,
                "chat_template_kwargs": {"enable_thinking": NVIDIA_ENABLE_THINKING},
            }
        )

    try:
        api_response = requests.post(
            LLM_API_URL,
            headers=headers,
            json=payload,
            timeout=LLM_TIMEOUT,
        )
        api_response.raise_for_status()
        data = api_response.json()
        answer = data["choices"][0]["message"]["content"]

        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("The LLM returned an empty response")

        logger.info("Chat request completed")
        if conversation_id:
            save_message(owner_key, conversation_id, "user", chat_request.message)
            save_message(owner_key, conversation_id, "assistant", answer.strip())
        return {"response": answer.strip()}

    except requests.Timeout:
        logger.warning("%s request timed out for model %s", LLM_PROVIDER, LLM_MODEL)
        raise HTTPException(
            status_code=504,
            detail="The model is taking too long to respond. Please try again.",
        )
    except requests.HTTPError as error:
        # Log provider details for troubleshooting without exposing credentials to the browser.
        status_code = error.response.status_code if error.response is not None else "unknown"
        try:
            error_data = error.response.json() if error.response is not None else {}
            error_message = error_data.get("error", {}).get("message", "No error message provided")
        except (ValueError, AttributeError):
            error_message = "Could not read the error response"

        logger.error("LLM provider %s returned HTTP %s: %s", LLM_PROVIDER, status_code, error_message)
        raise HTTPException(
            status_code=502,
            detail="The model provider could not process the request. Check the server log for details.",
        )
    except requests.RequestException:
        logger.exception("LLM API request failed")
        raise HTTPException(
            status_code=502,
            detail="Could not get a response from the LLM.",
        )
    except (KeyError, IndexError, TypeError, ValueError):
        logger.exception("LLM API returned an unexpected response")
        raise HTTPException(
            status_code=502,
            detail="The LLM returned an invalid response.",
        )


@app.post("/chat/stream")
async def chat_stream(chat_request: ChatRequest, http_request: Request):
    """Stream answer text as Server-Sent Events using a Pipecat pipeline."""
    if not LLM_API_KEY:
        logger.error("The API token is not configured for provider %s", LLM_PROVIDER)
        raise HTTPException(status_code=500, detail="The chatbot is missing its API token configuration.")

    owner_key = client_owner_key(http_request)
    conversation_id = require_conversation(owner_key, chat_request.chat_id)
    if chat_request.edit_message_id is not None:
        edited = edit_user_message(
            owner_key, conversation_id, chat_request.edit_message_id, chat_request.message
        )
        if not edited:
            raise HTTPException(status_code=404, detail="The message to edit was not found in this chat.")
        history = recent_messages(owner_key, conversation_id)
        if history:
            history = history[:-1]
        user_message_id = chat_request.edit_message_id
    else:
        history = recent_messages(owner_key, conversation_id)
        user_message_id = save_message(owner_key, conversation_id, "user", chat_request.message)

    async def generate():
        output_queue = asyncio.Queue()
        started = asyncio.Event()
        runner_task = None
        answer_parts = []
        answer_saved = False
        try:
            yield f"data: {json.dumps({'chat_id': conversation_id, 'user_message_id': user_message_id})}\n\n"
            yield f"data: {json.dumps({'status': 'Searching your knowledge files...'})}\n\n"
            matches = await asyncio.to_thread(retrieve, chat_request.message, owner_key, RAG_EMBEDDING_TOKEN)
            if matches:
                logger.info("Retrieved %d local document chunks for streaming chat", len(matches))
                sources = list(dict.fromkeys(item["source"] for item in matches))
                yield f"data: {json.dumps({'sources': sources}, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps({'status': 'Generating your answer...'})}\n\n"
            context = LLMContext(messages=history + [{"role": "user", "content": build_prompt(chat_request.message, matches)}])
            nvidia_stream_settings = {}
            if LLM_PROVIDER == "nvidia":
                nvidia_stream_settings = {
                    "temperature": 1,
                    "top_p": 0.95,
                    "max_tokens": NVIDIA_MAX_TOKENS,
                    "extra": {
                        "extra_body": {
                            "chat_template_kwargs": {
                                "enable_thinking": NVIDIA_ENABLE_THINKING
                            }
                        }
                    },
                }
            llm = OpenAILLMService(
                api_key=LLM_API_KEY,
                base_url=LLM_BASE_URL,
                settings=OpenAILLMService.Settings(model=LLM_MODEL, **nvidia_stream_settings),
                retry_timeout_secs=170,
            )
            pipeline = Pipeline([llm, StreamOutput(output_queue)])
            worker = PipelineWorker(
                pipeline,
                cancel_on_idle_timeout=False,
                enable_rtvi=False,
                enable_turn_tracking=False,
            )
            runner = WorkerRunner(handle_sigint=False)

            @worker.event_handler("on_pipeline_started")
            async def pipeline_started(_worker, _frame):
                started.set()

            @worker.event_handler("on_pipeline_error")
            async def pipeline_error(_worker, frame):
                category = getattr(frame, "category", None)
                category = getattr(category, "value", category) or "unknown"
                detail = getattr(frame, "error", "No provider error message was supplied")
                exception = getattr(frame, "exception", None)
                logger.error("Pipecat LLM request failed (category=%s): %s", category, detail)
                if exception:
                    logger.error("Pipecat exception: %s: %s", type(exception).__name__, exception)
                await output_queue.put(("error", "The model provider failed. Check the FastAPI terminal for details, then try again."))

            async def run_pipeline():
                await runner.add_workers(worker)
                await runner.run()

            runner_task = asyncio.create_task(run_pipeline())
            await asyncio.wait_for(started.wait(), timeout=20)
            await worker.queue_frame(LLMContextFrame(context=context))

            while True:
                try:
                    kind, value = await asyncio.wait_for(
                        output_queue.get(), timeout=STREAM_RESPONSE_TIMEOUT
                    )
                except asyncio.TimeoutError:
                    logger.warning(
                        "No stream output received from %s model %s within %s seconds",
                        LLM_PROVIDER,
                        LLM_MODEL,
                        STREAM_RESPONSE_TIMEOUT,
                    )
                    yield f"data: {json.dumps({'error': 'The model took too long to respond. Please try again.'})}\n\n"
                    break
                if kind == "token":
                    answer_parts.append(value)
                    yield f"data: {json.dumps({'token': value}, ensure_ascii=False)}\n\n"
                elif kind == "error":
                    yield f"data: {json.dumps({'error': value})}\n\n"
                    break
                else:
                    answer = "".join(answer_parts).strip()
                    if answer:
                        save_message(owner_key, conversation_id, "assistant", answer)
                        answer_saved = True
                    yield "data: [DONE]\n\n"
                    break
        except asyncio.TimeoutError:
            logger.warning("Pipecat pipeline did not start in time")
            yield f"data: {json.dumps({'error': 'The chatbot took too long to start. Please try again.'})}\n\n"
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Pipecat streaming request failed")
            yield f"data: {json.dumps({'error': 'Could not get a response from the LLM.'})}\n\n"
        finally:
            partial_answer = "".join(answer_parts).strip()
            if partial_answer and not answer_saved:
                save_message(owner_key, conversation_id, "assistant", partial_answer)
            if runner_task and not runner_task.done():
                runner_task.cancel()
            if runner_task:
                await asyncio.gather(runner_task, return_exceptions=True)
            logger.info("Streaming chat request finished")

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
