import sys
from datetime import datetime
from pathlib import Path
import config
from schemas.requests import ChatRequest
from services import bluhealth_service as svc
from utils.logging_config import setup_logging
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field

_SOAP_DIR = Path(__file__).resolve().parent.parent / "soap"
if str(_SOAP_DIR) not in sys.path:
    sys.path.insert(0, str(_SOAP_DIR))

from pdf_soap import generate_soap_pdf  # noqa: E402
from stt import analyze_conversation  # noqa: E402

setup_logging()

app = FastAPI(title="BluHealth API", version="2.5.0")

WORKSPACE_USER = config.DEFAULT_WORKSPACE_USER


class ConversationRequest(BaseModel):
    conversation: str = Field(..., min_length=1, description="Raw doctor-patient conversation text (may be unstructured).")


@app.on_event("startup")
async def startup_document_cleanup():
    import logging

    from utils.document_cleanup_scheduler import start_document_cleanup_scheduler

    try:
        svc.startup_purge_document_data()
    except BaseException as exc:
        logging.getLogger(__name__).warning(
            "Startup document purge failed (%s); API will continue without purge",
            exc,
        )
    start_document_cleanup_scheduler()


@app.on_event("shutdown")
async def shutdown_document_cleanup():
    from utils.document_cleanup_scheduler import stop_document_cleanup_scheduler

    stop_document_cleanup_scheduler()


app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
async def health():
    return svc.health_status()


@app.post("/api/process")
async def process_document(
    file: UploadFile = File(..., description="Healthcare PDF to convert into a Word report."),
):
    """Upload a PDF and download the BluHealth Word report."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded")

    workspace = svc.get_workspace(WORKSPACE_USER)
    uploaded = await svc.save_uploaded_files(WORKSPACE_USER, workspace, [file])

    if not uploaded:
        raise HTTPException(status_code=400, detail="No file uploaded")

    result = await svc.process_uploaded_files(WORKSPACE_USER, workspace, uploaded)
    return svc.build_docx_file_response(result)


@app.post("/api/chat")
async def chat(req: ChatRequest):
    return await svc.handle_chat(req, WORKSPACE_USER)


@app.post("/generate_soap_note")
def generate_soap_note(request: ConversationRequest):
    soap_note = analyze_conversation(request.conversation)
    return {"soap_note": soap_note}


@app.post("/generate_soap_pdf")
def generate_soap_pdf_endpoint(request: ConversationRequest):
    pdf_bytes, error = generate_soap_pdf(request.conversation)
    if error:
        raise HTTPException(status_code=400, detail=error)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="soap_note_{stamp}.pdf"',
            "Cache-Control": "no-store, no-cache, must-revalidate",
            "Pragma": "no-cache",
        },
    )

