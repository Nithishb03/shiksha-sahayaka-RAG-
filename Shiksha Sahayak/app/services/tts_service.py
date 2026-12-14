"""Text-to-speech generation using Gemini TTS."""

import logging
import os
import random
import string
import time
from pathlib import Path
from typing import Optional

from google import genai
from google.genai import types

from app.config import AppConfig

logger = logging.getLogger(__name__)


class TTSService:
    """Generate WAV speech files with Gemini's text-to-speech model."""

    def __init__(self) -> None:
        self.config = AppConfig
        self.audio_folder = self.config.AUDIO_FOLDER
        self._client = (
            genai.Client(api_key=self.config.GEMINI_API_KEY)
            if self.config.GEMINI_API_KEY else None
        )
        Path(self.audio_folder).mkdir(parents=True, exist_ok=True)
        logger.info("Gemini TTS initialized: %s (voice: %s)",
                    self.config.TTS_MODEL, self.config.TTS_VOICE)

    def synthesize(self, text: str) -> Optional[str]:
        # Vercel functions have ephemeral, non-static /tmp storage. Do not return
        # /static/audio URLs for files that the platform cannot serve reliably.
        if os.getenv('VERCEL'):
            logger.info("TTS file output is disabled on Vercel serverless deployments.")
            return None
        if not text or not text.strip():
            logger.warning("Empty text for TTS")
            return None
        if self._client is None:
            logger.error("GEMINI_API_KEY is not set; cannot synthesize speech")
            return None
        try:
            prompt = text.strip()
            if self.config.TTS_SPEED != 1:
                prompt = f"Speak at a speed of {self.config.TTS_SPEED}x. Text: {prompt}"
            response = self._client.models.generate_content(
                model=self.config.TTS_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_modalities=["AUDIO"],
                    speech_config=types.SpeechConfig(
                        voice_config=types.VoiceConfig(
                            prebuilt_voice_config=types.PrebuiltVoiceConfig(
                                voice_name=self.config.TTS_VOICE
                            )
                        )
                    ),
                ),
            )
            audio_data = next(
                (part.inline_data.data for part in (response.parts or [])
                 if getattr(part, "inline_data", None)),
                None,
            )
            if not audio_data:
                logger.error("Gemini TTS returned no audio data")
                return None
            filename = self._generate_filename()
            (Path(self.audio_folder) / filename).write_bytes(audio_data)
            return filename
        except Exception as exc:
            logger.error("Gemini TTS failed: %s", exc)
            return None

    @staticmethod
    def _generate_filename() -> str:
        rand = ''.join(random.choices(string.ascii_uppercase + string.digits, k=8))
        return f"{rand}.wav"

    def cleanup_old_files(self, max_age_hours: int = 24) -> int:
        cutoff = time.time() - (max_age_hours * 3600)
        cleaned = 0
        try:
            for audio_file in Path(self.audio_folder).glob("*.wav"):
                if audio_file.stat().st_mtime < cutoff:
                    audio_file.unlink()
                    cleaned += 1
            if cleaned:
                logger.info("Cleaned %d old audio files", cleaned)
        except Exception as exc:
            logger.error("Audio cleanup failed: %s", exc)
        return cleaned
