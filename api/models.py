from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class Message(BaseModel):
    """
    Single message in the conversation history.
    """

    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1)


class ChatRequest(BaseModel):
    """
    Request body for POST /chat.
    """

    messages: List[Message] = Field(..., min_length=1)


class Recommendation(BaseModel):
    """
    Single SHL assessment recommendation.
    """

    name: str
    url: str
    test_type: Optional[str] = None


class ChatResponse(BaseModel):
    """
    Response returned by POST /chat.
    """

    reply: str

    recommendations: List[Recommendation] = Field(
        default_factory=list,
        max_length=10,
    )

    end_of_conversation: bool