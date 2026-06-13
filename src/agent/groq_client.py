"""Thin Groq LLM client wrapper.

Wraps the Groq chat API (used for the Mixtral model in production). Prefers
LangChain's ``ChatGroq`` integration, then the native ``groq`` SDK, and returns
``None`` when neither is installed or no API key is configured — in which case
the agent transparently falls back to template-based generation.
"""

from __future__ import annotations

from src.config import CONFIG


class GroqClient:
    def __init__(self):
        self.enabled = CONFIG.cloud.groq_enabled
        self.model = CONFIG.cloud.groq_model
        self._backend = None
        self._kind = None
        if self.enabled:
            self._init_backend()

    def _init_backend(self) -> None:
        # 1) try LangChain ChatGroq
        try:
            from langchain_groq import ChatGroq

            self._backend = ChatGroq(model=self.model, api_key=CONFIG.cloud.groq_api_key)
            self._kind = "langchain"
            return
        except Exception:
            pass
        # 2) try native groq SDK
        try:
            from groq import Groq

            self._backend = Groq(api_key=CONFIG.cloud.groq_api_key)
            self._kind = "groq-sdk"
            return
        except Exception:
            self.enabled = False

    def generate(self, prompt: str, system: str = "You are an expert HR retention coach.") -> str | None:
        if not self.enabled or self._backend is None:
            return None
        try:
            if self._kind == "langchain":
                resp = self._backend.invoke([("system", system), ("human", prompt)])
                return getattr(resp, "content", str(resp))
            if self._kind == "groq-sdk":
                resp = self._backend.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": prompt},
                    ],
                )
                return resp.choices[0].message.content
        except Exception:
            return None
        return None
