"""Speech-to-text using Gemini audio understanding."""

import logging
import mimetypes
from pathlib import Path

from google import genai
from google.genai import types

from app.config import AppConfig

logger = logging.getLogger(__name__)


class STTService:
    """Transcribe uploaded audio with Gemini; return an empty string on failure."""

    def __init__(self) -> None:
        self.config = AppConfig
        self._client = (
            genai.Client(api_key=self.config.GEMINI_API_KEY)
            if self.config.GEMINI_API_KEY else None
        )
        logger.info("Gemini STT initialized (model: %s)", self.config.STT_MODEL)

    def transcribe(self, audio_file_path: str) -> str:
        if self._client is None:
            logger.error("GEMINI_API_KEY is not set; cannot transcribe audio")
            return ""
        audio_path = Path(audio_file_path)
        if not audio_path.is_file():
            logger.error("Audio file not found: %s", audio_file_path)
            return ""
        try:
            mime_type = mimetypes.guess_type(audio_path.name)[0] or "audio/webm"
            mime_type = {
                "video/webm": "audio/webm",
                "video/mp4": "audio/mp4",
                "audio/x-wav": "audio/wav",
            }.get(mime_type, mime_type)
            audio_bytes = audio_path.read_bytes()
            prompt = "Transcribe the spoken words verbatim. Return only the transcription."
            if self.config.STT_LANGUAGE:
                prompt += f" The spoken language is {self.config.STT_LANGUAGE}."
            if self.config.STT_PROMPT:
                prompt += f" Context: {self.config.STT_PROMPT}"
            response = self._client.models.generate_content(
                model=self.config.STT_MODEL,
                contents=[
                    types.Part.from_text(text=prompt),
                    types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
                ],
                config=types.GenerateContentConfig(
                    temperature=self.config.STT_TEMPERATURE,
                    max_output_tokens=8192,
                ),
            )
            text = (response.text or "").strip()
            logger.debug("Transcription successful: %.50s...", text)
            return text
        except Exception as exc:
            logger.error("Gemini transcription failed: %s", exc)
            return ""
