"""Provider-independent translation interface and deterministic mock translator."""
from dataclasses import dataclass
from typing import Protocol
from .models import TranslationChunk

import os
from dotenv import load_dotenv
from openai import OpenAI

@dataclass
class ChunkTranslation:
    chunk_id: str
    unit_index: int
    source_text: str
    translated_text: str
    model: str
    status: str = "translated"

class ChunkTranslator(Protocol):
    model_name: str
    def translate(self, source_text: str, preceding_context: str | None = None, following_context: str | None = None) -> str:
        """Translate source_text; context is for understanding, never for output."""

class OpenRouterTranslator:
    """Translates document chunks using an OpenRouter-hosted LLM."""

    def __init__(self):
        load_dotenv()

        api_key = os.getenv("OPENROUTER_API_KEY")
        self.model_name = os.getenv("HF_MODEL")

        if not api_key:
            raise ValueError("OPENROUTER_API_KEY not found in .env")

        if not self.model_name:
            raise ValueError("HF_MODEL not found in .env")

        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
            timeout=120.0,
        )

    def translate(
        self,
        source_text: str,
        preceding_context: str | None = None,
        following_context: str | None = None,
    ) -> str:

        if not source_text or not source_text.strip():
            raise ValueError("Cannot translate an empty chunk.")

        system_prompt = """
You are a professional English-to-Hindi document translator.

Translate the given current text into Hindi using Devanagari script.

Rules:
1. Translate the complete current text accurately.
2. Do not summarize, omit, or add information.
3. Preserve facts, numbers, meaning and structure.
4. Use preceding and following context only to understand continuity.
5. Never translate or reproduce the surrounding context.
6. Translate ONLY the current text.
7. Return only the Hindi translation.
"""

        user_prompt = f"""
PRECEDING CONTEXT:
{preceding_context or "None"}

CURRENT TEXT TO TRANSLATE:
{source_text}

FOLLOWING CONTEXT:
{following_context or "None"}

Translate only the current text into Hindi.
"""

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
            max_tokens=3000,
        )

        translated_text = response.choices[0].message.content

        if not translated_text or not translated_text.strip():
            raise RuntimeError("The model returned an empty translation.")

        return translated_text.strip()


from ollama import chat


class OllamaTranslator:
    """Translates document chunks using a locally running Ollama model."""

    def __init__(self, model_name="gemma3:4b"):
        self.model_name = model_name

    def translate(
        self,
        source_text: str,
        preceding_context: str | None = None,
        following_context: str | None = None,
    ) -> str:

        if not source_text or not source_text.strip():
            raise ValueError("Cannot translate an empty chunk.")

        system_prompt = """
You are a professional English-to-Hindi document translator.

Translate the given current text into Hindi using Devanagari script.

Rules:
1. Translate the complete current text accurately.
2. Do not summarize, omit, or add information.
3. Preserve facts, numbers, meaning and structure.
4. Use preceding and following context only to understand continuity.
5. Never translate or reproduce the surrounding context.
6. Translate ONLY the current text.
7. Return only the Hindi translation without explanations.
"""

        user_prompt = f"""
PRECEDING CONTEXT:
{preceding_context or "None"}

CURRENT TEXT TO TRANSLATE:
{source_text}

FOLLOWING CONTEXT:
{following_context or "None"}

Translate only the current text into Hindi.
"""

        response = chat(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            options={
                "temperature": 0.2,
            },
        )

        translated_text = response.message.content

        if not translated_text or not translated_text.strip():
            raise RuntimeError("Ollama returned an empty translation.")

        return translated_text.strip()
