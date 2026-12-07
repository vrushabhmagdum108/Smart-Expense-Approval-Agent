"""
Run settings - every knob you can turn in the web page (sliders, toggles).

Each field maps to a concept from the GenAI / Agentic AI syllabus, so you can
change it and see what happens. Defaults are the "safe, production" values.
"""
from typing import Literal

from pydantic import BaseModel, Field


class GenParams(BaseModel):
    """LLM generation parameters (syllabus 54-55)."""
    temperature: float = Field(0.0, ge=0, le=2, description="0 = always the same answer, higher = more random")
    top_p: float = Field(1.0, ge=0.05, le=1, description="nucleus sampling: keep the smallest set of tokens whose "
                                                          "probabilities add up to top_p (1 = off)")
    top_k: int = Field(0, ge=0, le=100, description="only sample from the k most likely next tokens (0 = off)")
    max_tokens: int = Field(4096, ge=128, le=8192, description="hard limit on the length of the reply")
    stop: list[str] = Field(default_factory=list, max_length=4, description="stop generating when this text appears")


class RagSettings(BaseModel):
    """Retrieval settings for the Policy Agent (syllabus 80-88)."""
    method: Literal["tfidf", "dense", "hybrid"] = "tfidf"
    alpha: float = Field(0.5, ge=0, le=1, description="hybrid: weight of dense (1) vs keyword (0) scores")
    top_k: int = Field(4, ge=1, le=10, description="how many policy chunks go into the prompt")
    threshold: float = Field(0.03, ge=0, le=0.9, description="drop chunks with a lower similarity")
    query_rewrite: bool = False
    rerank: bool = False


class AgentSettings(BaseModel):
    """How the agents think and how the workflow is wired (syllabus 65-66, 107-114)."""
    prompt_style: Literal["zero_shot", "few_shot", "cot"] = "zero_shot"
    fraud_mode: Literal["workflow", "react"] = "workflow"
    react_max_steps: int = Field(5, ge=2, le=8)
    reflection: bool = False
    judge: bool = False
    conditional_routing: bool = True
    parallel: bool = True


class SafetySettings(BaseModel):
    """Input guard (syllabus 70-72)."""
    pii_masking: bool = True
    injection_guard: bool = True


class RunSettings(BaseModel):
    gen: GenParams = Field(default_factory=GenParams)
    rag: RagSettings = Field(default_factory=RagSettings)
    agents: AgentSettings = Field(default_factory=AgentSettings)
    safety: SafetySettings = Field(default_factory=SafetySettings)
    cache: bool = False
    provider: str = ""   # empty = use .env
    model: str = ""      # empty = default / automatic
