"""LLM gateway with automatic provider failover.

Supported providers: OpenAI, Gemini, and Groq.
The gateway tries the primary provider first. It uses the fallback provider
when the primary call fails, returns an empty answer, or returns an
"I could not answer" response.
"""
import os


FALLBACK_RESPONSE = "I could not find this information in the provided dataset."

PROVIDER_ENV = {
    "OpenAI": {
        "api_key": "OPENAI_API_KEY",
        "model_key": "OPENAI_MODEL",
        "default_model": "gpt-6-luna",
    },
    "Gemini": {
        "api_key": "GEMINI_API_KEY",
        "model_key": "GEMINI_MODEL",
        "default_model": "gemini-3.8-flash",
    },
    "Groq": {
        "api_key": "GROQ_API_KEY",
        "model_key": "GROQ_MODEL",
        "default_model": "openai/gpt-oss-120b",
    },
}


class LLM:
    """Generate grounded answers and retry with a second LLM when needed."""

    def __init__(self, primary_provider="OpenAI", fallback_provider="Gemini"):
        if primary_provider not in PROVIDER_ENV:
            raise ValueError(f"Unsupported primary LLM: {primary_provider}")
        if fallback_provider not in PROVIDER_ENV and fallback_provider is not None:
            raise ValueError(f"Unsupported fallback LLM: {fallback_provider}")
        if primary_provider == fallback_provider:
            raise ValueError("Primary and fallback LLM must be different providers.")

        self.primary_provider = primary_provider
        self.fallback_provider = fallback_provider
        self.last_used_provider = None
        self.last_attempts = []

    def _build_prompt(self, question, retrieved_documents):
        context = "\n\n".join(
            f"[Record {item['id']}] {item['text']}"
            for item in retrieved_documents
        )
        system_prompt = (
            "You are a college FAQ assistant. Answer using only the dataset context "
            "provided by the user. Do not use outside knowledge, assumptions, or "
            "invented details. If the context does not contain the answer, reply "
            f"exactly: {FALLBACK_RESPONSE} "
            "Keep the answer concise. Do not claim facts that are not stated in the context."
        )
        user_prompt = f"Dataset context:\n{context}\n\nQuestion: {question}"
        return system_prompt, user_prompt

    @staticmethod
    def _is_unanswered(answer):
        """Recognize the required fallback and common no-answer variations."""
        if not answer:
            return True

        text = answer.strip().lower().lstrip("-•* ")
        no_answer_starts = (
            FALLBACK_RESPONSE.lower(),
            "i could not find",
            "i couldn't find",
            "i cannot answer based on the provided context",
            "i can't answer based on the provided context",
            "the provided context does not contain",
            "the context does not contain",
            "there is not enough information in the context",
            "there isn't enough information in the context",
            "the dataset does not contain",
        )
        return any(text.startswith(start) for start in no_answer_starts)

    def _call_provider(self, provider, system_prompt, user_prompt):
        settings = PROVIDER_ENV[provider]
        api_key = os.getenv(settings["api_key"])
        if not api_key:
            raise RuntimeError(f"{settings['api_key']} is not configured.")

        model_name = os.getenv(settings["model_key"], settings["default_model"])

        if provider == "OpenAI":
            from openai import OpenAI

            client = OpenAI(api_key=api_key)
            response = client.responses.create(
                model=model_name,
                instructions=system_prompt,
                input=user_prompt,
            )
            return (response.output_text or "").strip()

        if provider == "Gemini":
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=api_key)
            response = client.models.generate_content(
                model=model_name,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0,
                ),
            )
            return (response.text or "").strip()

        if provider == "Groq":
            from groq import Groq

            client = Groq(api_key=api_key)
            response = client.chat.completions.create(
                model=model_name,
                temperature=0,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            content = response.choices[0].message.content
            return (content or "").strip()

        raise ValueError(f"Unsupported LLM provider: {provider}")

    def generate_answer(self, question, retrieved_documents):
        """Try the primary LLM, then the configured fallback LLM if needed."""
        system_prompt, user_prompt = self._build_prompt(question, retrieved_documents)
        providers = [self.primary_provider]
        if self.fallback_provider:
            providers.append(self.fallback_provider)

        self.last_used_provider = None
        self.last_attempts = []
        errors = []

        for provider in providers:
            try:
                answer = self._call_provider(provider, system_prompt, user_prompt)
                if self._is_unanswered(answer):
                    self.last_attempts.append(f"{provider}: returned no dataset-based answer")
                    continue

                self.last_used_provider = provider
                if provider != self.primary_provider:
                    self.last_attempts.append(
                        f"{self.primary_provider} did not answer; {provider} provided the response."
                    )
                return answer
            except Exception as error:
                # Keep the message useful without exposing credentials or request data.
                error_message = str(error).splitlines()[0][:180]
                errors.append(f"{provider}: {error_message}")
                self.last_attempts.append(f"{provider}: request failed")

        if errors:
            details = "; ".join(errors)
            raise RuntimeError(
                "All configured LLM attempts failed. Check the API keys, model names, "
                f"provider access, and network connection. Details: {details}"
            )

        return FALLBACK_RESPONSE
