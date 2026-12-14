"""Regression tests for low-latency RAG provider outage handling."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from app.services.llm_service import LLMService
from app.services.model_quota_manager import ModelQuotaManager
from app.services.prompt_manager import PromptManager


class ProviderUnavailable(Exception):
    code = 503


class ImmediateRAGFallbackTests(unittest.TestCase):
    def test_transient_primary_failure_does_not_wait_for_fallback_model(self):
        service = object.__new__(LLMService)
        service.config = SimpleNamespace(
            LLM_MODEL="gemini-primary",
            LLM_FALLBACK_MODELS=("gemini-secondary",),
            LLM_MAX_TOKENS=512,
        )
        service.prompt_manager = PromptManager()
        service._quota_manager = ModelQuotaManager()
        generate_content = Mock(side_effect=ProviderUnavailable("503 UNAVAILABLE"))
        service._client = SimpleNamespace(
            models=SimpleNamespace(generate_content=generate_content)
        )
        chunks = [{
            "chunk_id": "chunk-1",
            "page": 1,
            "source": "notes.pdf",
            "page_content": "The document states that photosynthesis converts light energy.",
        }]

        result = service.generate_rag(
            user_query="What does the document say about photosynthesis?",
            retrieved_chunks=chunks,
            session_id="fast-fallback-test",
        )

        self.assertTrue(result.rag_answer.grounded)
        self.assertIn(chunks[0]["page_content"], result.text)
        self.assertEqual(
            [citation.chunk_id for citation in result.rag_answer.citations],
            ["chunk-1"],
        )
        # A second provider request would reintroduce the avoidable delay.
        self.assertEqual(generate_content.call_count, 1)
        self.assertEqual(
            generate_content.call_args.kwargs["model"],
            "gemini-primary",
        )


if __name__ == "__main__":
    unittest.main()
