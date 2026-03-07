#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Forge LLM service implementation using OpenAI-compatible interface."""

from dataclasses import dataclass
from typing import Optional

from loguru import logger

from pipecat.services.openai.base_llm import OpenAILLMSettings
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.settings import _warn_deprecated_param


@dataclass
class ForgeLLMSettings(OpenAILLMSettings):
    """Settings for ForgeLLMService."""

    pass


class ForgeLLMService(OpenAILLMService):
    """A service for interacting with Forge's API using the OpenAI-compatible interface.

    This service extends OpenAILLMService to connect to Forge's API endpoint while
    maintaining full compatibility with OpenAI's interface and functionality.
    """

    _settings: ForgeLLMSettings

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        base_url: str,
        model: Optional[str] = None,
        settings: Optional[ForgeLLMSettings] = None,
        **kwargs,
    ):
        """Initialize the Forge LLM service.

        Args:
            api_key: The API key for accessing Forge's API. If None, will attempt
                to read from environment variables.
            base_url: The base URL for Forge API (OpenAI-compatible).
            model: The provider/model identifier to use. Defaults to "openai/gpt-4o-mini".

                .. deprecated:: 0.0.105
                    Use ``settings=OpenAILLMSettings(model=...)`` instead.

            settings: Runtime-updatable settings. When provided alongside deprecated
                parameters, ``settings`` values take precedence.
            **kwargs: Additional keyword arguments passed to OpenAILLMService.
        """
        # 1. Initialize default_settings with hardcoded defaults
        default_settings = ForgeLLMSettings(model="openai/gpt-4o-mini")

        # 2. Apply direct init arg overrides (deprecated)
        if model is not None:
            _warn_deprecated_param("model", ForgeLLMSettings, "model")
            default_settings.model = model

        # 3. (No step 3, as there's no params object to apply)

        # 4. Apply settings delta (canonical API, always wins)
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(api_key=api_key, base_url=base_url, settings=default_settings, **kwargs)

    def create_client(self, api_key=None, base_url=None, **kwargs):
        """Create OpenAI-compatible client for Forge API endpoint.

        Args:
            api_key: The API key for authentication. If None, uses instance key.
            base_url: The base URL for the API. If None, uses instance URL.
            **kwargs: Additional arguments passed to the client constructor.

        Returns:
            An OpenAI-compatible client configured for Forge API.
        """
        logger.debug(f"Creating Forge client with api {base_url}")
        return super().create_client(api_key, base_url, **kwargs)
