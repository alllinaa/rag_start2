from pydantic import BaseModel, Field, field_validator


class PredictRequest(BaseModel):
    letter: str = Field(..., min_length=10, max_length=5000)
    model: str = Field("onnx", pattern="^(onnx|bm25)$")
    use_llm: bool = False

    @field_validator("letter")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Письмо не должно быть пустым")
        return v.strip()


class ProductOut(BaseModel):
    id: str
    name: str
    score: float | None = None
    description: str


class PredictResponse(BaseModel):
    fields: dict
    requirements: dict
    products: list[ProductOut]
    missing: list[str]
    answer: str
    problems: list[str]
    model_version: str
    inference_ms: float