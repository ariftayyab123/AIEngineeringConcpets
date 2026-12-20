import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_ollama import ChatOllama
from langchain_openrouter import ChatOpenRouter


# Load the project-local environment settings and construct the configured chat
# model. The prototype supports local Ollama and OpenRouter; credentials stay
# outside source code. Timeout and token settings bound provider calls. Return
# a BaseChatModel so agent construction can use either provider without
# changing its tool interface.
def initialize_model() -> BaseChatModel:
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    provider = os.environ.get("LLM_PROVIDER", "openai_compatible").strip().lower()
    timeout_seconds = int(os.environ["LLM_TIMEOUT_SECONDS"])
    output_tokens = int(os.environ["LLM_OUTPUT_TOKENS"])
    if timeout_seconds <= 0:
        raise ValueError("LLM_TIMEOUT_SECONDS must be a positive integer.")
    if output_tokens <= 0:
        raise ValueError("LLM_OUTPUT_TOKENS must be a positive integer.")

    if provider == "ollama":
        return ChatOllama(
            model=os.environ["LLM_MODEL"],
            base_url=os.environ["LLM_BASE_URL"],
            temperature=0,
            reasoning=False,
            num_predict=output_tokens,
            client_kwargs={"timeout": timeout_seconds},
        )
    if provider not in ("openai_compatible", "openrouter"):
        raise ValueError(f"Unsupported LLM_PROVIDER: {provider}")

    api_key = os.environ.get("LLM_API_KEY", "").strip()
    if not api_key:
        raise ValueError("Set LLM_API_KEY in the project .env file or process environment.")

    return ChatOpenRouter(
        model=os.environ["LLM_MODEL"],
        api_key=api_key,
        base_url=os.environ["LLM_BASE_URL"],
        timeout=timeout_seconds * 1000,
        max_tokens=output_tokens,
        max_retries=int(os.environ["LLM_RETRY_ATTEMPTS"]),
    )


# Purpose: Test configured model connectivity.
# Why: Allow the model experiment workflow to run independently.
# Input: Command-line options or module defaults.
# Output: Console output.
# Design: Validation: Expected an AIMessage with a nonempty text response.
def main() -> None:
    try:
        model = initialize_model()
    except (KeyError, ValueError) as error:
        raise SystemExit(f"Configuration error: {error}") from error

    response = model.invoke("Explain what an invoice is in one sentence.")
    if not isinstance(response, AIMessage) or not response.text.strip():
        raise ValueError("Expected an AIMessage with a nonempty text response.")
    print(f"Provider: {'Ollama' if isinstance(model, ChatOllama) else 'OpenRouter'}")
    print(f"Model: {model.model}")
    print(f"Response type: {type(response).__name__}")
    print(f"Response: {response.content}")


if __name__ == "__main__":
    main()
