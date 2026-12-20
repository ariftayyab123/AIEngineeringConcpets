import os
import unittest
from unittest.mock import patch

from .model_experiment import initialize_model


class ModelConfigurationTests(unittest.TestCase):
    # Purpose: Prepare the test fixtures.
    # Why: Keep the tests independent and repeatable.
    # Input: Test instance or class from unittest.
    # Output: No return value; updates test resources.
    # Design: Run before the test scope.
    def setUp(self) -> None:
        self.settings = {
            "LLM_MODEL": "qwen3.5:4b",
            "LLM_BASE_URL": "http://localhost:11434",
            "LLM_TIMEOUT_SECONDS": "180",
            "LLM_OUTPUT_TOKENS": "4096",
        }

    # Purpose: Check ollama without api key.
    # Why: Detect a regression in model experiment.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Check the expected condition with assertions.
    def test_ollama_without_api_key(self) -> None:
        with (
            patch.dict(os.environ, {**self.settings, "LLM_PROVIDER": "ollama"}, clear=True),
            patch("agent.model_experiment.load_dotenv"),
            patch("agent.model_experiment.ChatOllama") as model_type,
        ):
            self.assertIs(initialize_model(), model_type.return_value)
            model_type.assert_called_once_with(
                model="qwen3.5:4b", base_url="http://localhost:11434",
                temperature=0, reasoning=False, num_predict=4096,
                client_kwargs={"timeout": 180},
            )

    # Purpose: Check openrouter configuration.
    # Why: Detect a regression in model experiment.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_openrouter_configuration(self) -> None:
        settings = {
            **self.settings, "LLM_PROVIDER": "openai_compatible",
            "LLM_MODEL": "openai/gpt-4o-mini",
            "LLM_BASE_URL": "https://openrouter.ai/api/v1",
            "LLM_API_KEY": "test-placeholder", "LLM_RETRY_ATTEMPTS": "2",
        }
        with (
            patch.dict(os.environ, settings, clear=True),
            patch("agent.model_experiment.load_dotenv"),
            patch("agent.model_experiment.ChatOpenRouter") as model_type,
        ):
            self.assertIs(initialize_model(), model_type.return_value)
            self.assertEqual(model_type.call_args.kwargs["timeout"], 180000)
            self.assertEqual(model_type.call_args.kwargs["max_tokens"], 4096)
            self.assertEqual(model_type.call_args.kwargs["max_retries"], 2)

    # Purpose: Check unknown provider.
    # Why: Detect a regression in model experiment.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_unknown_provider(self) -> None:
        with (
            patch.dict(os.environ, {**self.settings, "LLM_PROVIDER": "unknown"}, clear=True),
            patch("agent.model_experiment.load_dotenv"),
            self.assertRaisesRegex(ValueError, "Unsupported LLM_PROVIDER"),
        ):
            initialize_model()


if __name__ == "__main__":
    unittest.main()
