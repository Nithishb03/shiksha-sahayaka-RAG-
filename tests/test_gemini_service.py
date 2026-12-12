"""Offline unit tests for the Google Gemini service adapter."""
from types import SimpleNamespace
from unittest.mock import patch

from app.services.llm_service import LLMService
from app.services.prompt_manager import PromptManager


def test_generate_uses_gemini_models_api_and_maps_history():
    class FakeModels:
        def generate_content(self, **kwargs):
            assert kwargs["model"] == "gemini-test"
            assert kwargs["config"].system_instruction
            assert [item.role for item in kwargs["contents"]] == ["user", "model", "user"]
            return SimpleNamespace(
                text="A **simple** answer.",
                usage_metadata=SimpleNamespace(
                    prompt_token_count=12, cached_content_token_count=2,
                    candidates_token_count=5,
                ),
            )

    service = LLMService.__new__(LLMService)
    service.config = SimpleNamespace(
        LLM_MODEL="gemini-test", LLM_TEMPERATURE=0.2, LLM_MAX_TOKENS=100
    )
    service.prompt_manager = PromptManager()
    service._client = SimpleNamespace(models=FakeModels())
    result = service.generate("New question", [{"role": "user", "content": "Earlier"},
                                                {"role": "assistant", "content": "Earlier answer"}])
    assert result.text == "A simple answer."
    assert result.prompt_tokens == 12
    assert result.cached_tokens == 2
    assert result.completion_tokens == 5


def test_missing_gemini_client_returns_configuration_message():
    service = LLMService.__new__(LLMService)
    service.config = SimpleNamespace()
    service.prompt_manager = PromptManager()
    service._client = None
    assert "GEMINI_API_KEY" in service.generate("question").text



def test_gemini_stt_transcribes_uploaded_audio(tmp_path, monkeypatch):
    from app.config import AppConfig
    from app.services import stt_service

    audio_path = tmp_path / "sample.webm"
    audio_path.write_bytes(b"fake-audio")

    class FakeModels:
        def generate_content(self, **kwargs):
            assert kwargs["model"] == "stt-test-model"
            return SimpleNamespace(text="What is photosynthesis?")

    monkeypatch.setattr(AppConfig, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(AppConfig, "STT_MODEL", "stt-test-model")
    monkeypatch.setattr(stt_service.genai, "Client", lambda **kwargs: SimpleNamespace(models=FakeModels()))
    assert stt_service.STTService().transcribe(str(audio_path)) == "What is photosynthesis?"


def test_gemini_tts_writes_returned_audio(tmp_path, monkeypatch):
    from app.config import AppConfig
    from app.services import tts_service

    class FakeModels:
        def generate_content(self, **kwargs):
            assert kwargs["model"] == "tts-test-model"
            return SimpleNamespace(parts=[SimpleNamespace(
                inline_data=SimpleNamespace(data=b"RIFF-test-wav")
            )])

    monkeypatch.setattr(AppConfig, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(AppConfig, "AUDIO_FOLDER", str(tmp_path))
    monkeypatch.setattr(AppConfig, "TTS_MODEL", "tts-test-model")
    monkeypatch.setattr(AppConfig, "TTS_VOICE", "Aoede")
    monkeypatch.setattr(AppConfig, "TTS_SPEED", 1)
    monkeypatch.setattr(tts_service.genai, "Client", lambda **kwargs: SimpleNamespace(models=FakeModels()))
    filename = tts_service.TTSService().synthesize("Hello student")
    assert filename.endswith(".wav")
    assert (tmp_path / filename).read_bytes() == b"RIFF-test-wav"
