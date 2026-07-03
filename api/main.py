import logging

from fastapi import FastAPI, HTTPException

from agent.agent import SHLAgent
from api.models import ChatRequest, ChatResponse


# ---------------------------------------------------------
# Logging
# ---------------------------------------------------------

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------

app = FastAPI(
    title="SHL Conversational Assessment Recommender",
    version="1.0.0",
)


# ---------------------------------------------------------
# Load Agent Once
# ---------------------------------------------------------

try:
    agent = SHLAgent()
    logger.info("SHL Agent initialized successfully.")

except Exception:
    logger.exception("Failed to initialize SHL Agent.")
    raise


# ---------------------------------------------------------
# Health Endpoint
# ---------------------------------------------------------

@app.get("/health")
async def health():
    """
    Health check endpoint required by the SHL evaluation.
    """

    return {
        "status": "ok"
    }


# ---------------------------------------------------------
# Chat Endpoint
# ---------------------------------------------------------

@app.post(
    "/chat",
    response_model=ChatResponse,
)
async def chat(request: ChatRequest):
    """
    Stateless chat endpoint.

    Every request contains the complete conversation
    history. No conversation state is stored by the API.
    """

    try:

        response = agent.chat(
            [message.model_dump() for message in request.messages]
        )

        return ChatResponse(**response)

    except HTTPException:
        raise

    except Exception:

        logger.exception("Unhandled exception while processing /chat.")

        raise HTTPException(
            status_code=500,
            detail="Internal server error.",
        )