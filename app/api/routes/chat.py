from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter(prefix="/chat", tags=["chat"])

class ChatRequest(BaseModel):
    message: str

class ChatResponse(BaseModel):
    reply: str

@router.post("", response_model=ChatResponse)
def chat_endpoint(payload: ChatRequest) -> ChatResponse:
    # TEMP STUB: we'll wire the real LLM next step
    user_msg = payload.message.strip()
    if not user_msg:
        return ChatResponse(reply="Say something, and I'll respond 🙂")
    return ChatResponse(reply=f"(stub) You said: {user_msg}")
