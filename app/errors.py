from collections.abc import Awaitable
from typing import TypeVar

import httpx
from google.genai.errors import APIError
from langsmith import tracing_context

T = TypeVar("T")


class LeaseError(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status = status
        self.code = code
        super().__init__(message)


def invalid_output():
    return LeaseError(502, "invalid_model_output", "The model returned an answer that could not be verified.")


def step_limit(tool_limit: int):
    return LeaseError(
        422, "agent_step_limit",
        f"The agent reached its per-question limit of {tool_limit} tool attempts or {tool_limit + 1} model rounds.",
    )


async def model_result(operation: Awaitable[T]) -> T:
    try:
        with tracing_context(enabled=False):
            return await operation
    except LeaseError:
        raise
    except (TimeoutError, httpx.TimeoutException):
        raise LeaseError(504, "model_timeout", "The model timed out. Try again.") from None
    except httpx.TransportError:
        raise LeaseError(503, "model_unavailable", "Gemini could not be reached.") from None
    except Exception as error:
        provider_error = error if isinstance(error, APIError) else error.__cause__
        if isinstance(provider_error, APIError):
            code = provider_error.code
            if code in (408, 504):
                raise LeaseError(504, "model_timeout", "The model timed out. Try again.") from None
            if code in (401, 403, 404):
                raise LeaseError(503, "model_configuration", "Check Gemini credentials and model access.") from None
            if code == 429 or (code is not None and code >= 500):
                raise LeaseError(503, "model_unavailable", "Gemini is temporarily unavailable. Try again later.") from None
        raise invalid_output() from None

