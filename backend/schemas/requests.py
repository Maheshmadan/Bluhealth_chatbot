from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str
    mode: str = Field(default="chat", description="chat | process")
    generate_report: bool = Field(
        default=False,
        description="Force DOCX generation with chat response",
    )

