"""
FastAPI inference server for the CiteXtral factual summarization model.

Provides:
  POST /summarize   — run joint extractive+abstractive summarization
  GET  /health      — liveness/readiness probe

The model is loaded once at startup via the lifespan context manager
to avoid cold-start overhead on every request.

Start with:
    uvicorn factsumm.serve:app --host 0.0.0.0 --port 8000
"""

import logging
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# Global model instance, initialized during startup
_model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Load the summarization model on startup and release resources on shutdown.

    The model is stored in the module-level `_model` variable so it can be
    accessed by route handlers without re-loading on each request.
    """
    global _model
    logger.info("Loading CiteXtral summarization model...")
    try:
        from factsumm.models.mixtralsumm import MixtralSumm

        _model = MixtralSumm()
        logger.info("Model loaded successfully.")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise

    yield

    logger.info("Shutting down — releasing model resources.")
    _model = None


app = FastAPI(
    title="Factual Summarization API",
    description=(
        "Citation-aware joint extractive+abstractive summarization of customer "
        "support dialogues using CiteXtral (Mixtral-8x7B-Instruct + LoRA)."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


class SummarizeRequest(BaseModel):
    dialogue: str = Field(
        ...,
        description="Customer support dialogue text, with speaker turns separated by newlines.",
        example=(
            "Agent: Thank you for contacting support. How can I help you today?\n"
            "Customer: My account has been locked for 3 days and I can't log in.\n"
            "Agent: I'm sorry to hear that. I can reset your account access right now."
        ),
    )
    max_new_tokens: int = Field(
        default=450,
        ge=50,
        le=1024,
        description="Maximum number of new tokens to generate.",
    )


class SummarizeResponse(BaseModel):
    extractive_summary: str = Field(
        ...,
        description="Key sentences extracted directly from the dialogue, numbered for citation.",
    )
    abstractive_summary: str = Field(
        ...,
        description=(
            "Abstractive summary sentences with inline citation references {1,2} "
            "and semantic tags {ISSUE}, {RESOLUTION}, etc."
        ),
    )
    model_name: Optional[str] = Field(
        default=None,
        description="Name of the model used for inference.",
    )


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check() -> HealthResponse:
    """
    Liveness and readiness probe.

    Returns 200 if the service is running. If the model has not been
    loaded yet (e.g., still initializing), `model_loaded` will be False.
    """
    return HealthResponse(
        status="ok",
        model_loaded=_model is not None,
    )


@app.post("/summarize", response_model=SummarizeResponse, tags=["Inference"])
async def summarize(request: SummarizeRequest) -> SummarizeResponse:
    """
    Generate a joint extractive and abstractive summary for a customer support dialogue.

    The extractive summary selects key sentences from the dialogue and numbers them.
    The abstractive summary produces concise summary sentences with inline citation
    references (e.g. {1,2}) and semantic tags (e.g. {ISSUE}, {RESOLUTION}).

    Parameters
    ----------
    request : SummarizeRequest
        The dialogue text and optional generation parameters.

    Returns
    -------
    SummarizeResponse
        Structured response with extractive and abstractive summary sections.

    Raises
    ------
    HTTPException (503)
        If the model has not been loaded yet.
    HTTPException (500)
        If inference fails.
    """
    if _model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded. The service may still be initializing.",
        )

    if not request.dialogue.strip():
        raise HTTPException(
            status_code=400,
            detail="Dialogue text cannot be empty.",
        )

    # Temporarily override max_new_tokens if specified in request
    original_max_new_tokens = getattr(_model, "max_new_tokens", 450)
    _model.max_new_tokens = request.max_new_tokens

    try:
        raw_output = _model.invoke_extsum_abssum(request.dialogue)
    except Exception as e:
        logger.error(f"Inference error: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Inference failed: {str(e)}",
        )
    finally:
        _model.max_new_tokens = original_max_new_tokens

    # Parse extractive and abstractive sections from the raw output
    extractive_summary, abstractive_summary = _parse_output(raw_output)

    return SummarizeResponse(
        extractive_summary=extractive_summary,
        abstractive_summary=abstractive_summary,
        model_name=getattr(_model, "model_name", "mixtralsumm"),
    )


def _parse_output(raw_output: str) -> tuple:
    """
    Split the raw model output into extractive and abstractive sections.

    The model separates the two sections with a double newline. If this
    separator is not present, the full output is used for both sections.

    Parameters
    ----------
    raw_output : str
        Full text output from `invoke_extsum_abssum`.

    Returns
    -------
    tuple of (str, str)
        (extractive_summary, abstractive_summary)
    """
    if "\n\n" in raw_output:
        parts = raw_output.split("\n\n", maxsplit=1)
        if len(parts[0].strip()) > 10:
            return parts[0].strip(), parts[1].strip()
        elif len(parts) > 1:
            sub_parts = parts[1].split("\n\n", maxsplit=1)
            return sub_parts[0].strip(), sub_parts[1].strip() if len(sub_parts) > 1 else parts[1].strip()

    return raw_output.strip(), raw_output.strip()
