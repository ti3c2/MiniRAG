"""
OpenAI LLM Interface Module
==========================

This module provides interfaces for interacting with openai's language models,
including text generation and embedding capabilities.

Author: Lightrag team
Created: 2024-01-24
License: MIT License

Copyright (c) 2024 Lightrag

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

Version: 1.0.0

Change Log:
- 1.0.0 (2024-01-24): Initial release
    * Added async chat completion support
    * Added embedding generation
    * Added stream response capability

Dependencies:
    - openai
    - numpy
    - pipmaster
    - Python >= 3.10

Usage:
    from llm_interfaces.openai import openai_model_complete, openai_embed
"""

__version__ = "1.0.0"
__author__ = "lightrag Team"
__status__ = "Production"


import sys
import os
from pathlib import Path

if sys.version_info < (3, 9):
    from typing import AsyncIterator
else:
    from collections.abc import AsyncIterator
import pipmaster as pm  # Pipmaster for dynamic library install

# install specific modules
if not pm.is_installed("openai"):
    pm.install("openai")

from openai import (
    AsyncOpenAI,
    APIConnectionError,
    RateLimitError,
    APITimeoutError,
)
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)
from minirag.utils import (
    wrap_embedding_func_with_attrs,
    locate_json_string_body_from_string,
    safe_unicode_decode,
    logger,
)
from pydantic import BaseModel
from typing import List
import numpy as np
from typing import Union

import httpx

from transformers import AutoTokenizer
import tiktoken

from functools import lru_cache

from src.settings import settings


def _get_setting(name: str, default: str | None) -> str | None:
    value = getattr(settings, name, None) if settings else None
    if value is not None:
        return value
    return default


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=4, max=10),
    retry=retry_if_exception_type(
        (RateLimitError, APIConnectionError, APITimeoutError)
    ),
)
class GPTKeywordExtractionFormat(BaseModel):
    high_level_keywords: List[str]
    low_level_keywords: List[str]


async def openai_complete_if_cache(
    model,
    prompt,
    system_prompt=None,
    history_messages=[],
    base_url=None,
    api_key=None,
    **kwargs,
) -> str:
    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key
    api_key = (
        api_key or os.getenv("OPENAI_API_KEY") or _get_setting("openai_api_key", None)
    )
    base_url = (
        base_url
        or os.getenv("OPENAI_API_BASE")
        or _get_setting("openai_api_base", None)
    )
    openai_async_client = AsyncOpenAI(
        api_key=api_key,
        base_url=base_url,
        http_client=(
            httpx.AsyncClient(proxy=os.getenv("PROXY_URL"))
            if os.getenv("OPENAI_USE_PROXY") == "1"
            else None
        ),
    )
    kwargs.pop("hashing_kv", None)
    kwargs.pop("keyword_extraction", None)
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.extend(history_messages)
    messages.append({"role": "user", "content": prompt})

    # 添加日志输出
    logger.debug("===== Query Input to LLM =====")
    logger.debug(f"System prompt: {system_prompt}")
    logger.debug(f"Query: {prompt}")
    logger.debug("Full context:")
    # print(f"System prompt: {system_prompt}")
    # print(f"Query: {prompt}")
    # print(f"Full context: {messages}")
    if "response_format" in kwargs:
        response = await openai_async_client.beta.chat.completions.parse(
            model=model, messages=messages, **kwargs
        )
    else:
        response = await openai_async_client.chat.completions.create(
            model=model, messages=messages, **kwargs
        )

    if hasattr(response, "__aiter__"):

        async def inner():
            async for chunk in response:
                content = chunk.choices[0].delta.content
                if content is None:
                    continue
                if r"\u" in content:
                    content = safe_unicode_decode(content.encode("utf-8"))
                yield content

        return inner()
    else:
        if not response or not hasattr(response, "choices") or not response.choices:
            logger.error("No valid choices returned. Full response: %s", response)
            return ""  # or raise a more specific exception
        content = response.choices[0].message.content
        if content is None:
            logger.error("The message content is None. Full response: %s", response)
            return ""
        if r"\u" in content:
            content = safe_unicode_decode(content.encode("utf-8"))
        return content


async def openai_complete(
    prompt, system_prompt=None, history_messages=[], keyword_extraction=False, **kwargs
) -> Union[str, AsyncIterator[str]]:
    keyword_extraction = kwargs.pop("keyword_extraction", None)
    if keyword_extraction:
        kwargs["response_format"] = "json"
    model_name = kwargs["hashing_kv"].global_config["llm_model_name"]
    return await openai_complete_if_cache(
        model_name,
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        **kwargs,
    )


async def openai_custom_complete(
    prompt, system_prompt=None, history_messages=[], keyword_extraction=False, **kwargs
) -> str:
    keyword_extraction = kwargs.pop("keyword_extraction", None)
    if keyword_extraction:
        kwargs["response_format"] = GPTKeywordExtractionFormat
    return await openai_complete_if_cache(
        os.getenv("OPENAI_MODEL"),
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        **kwargs,
    )


async def gpt_4o_complete(
    prompt, system_prompt=None, history_messages=[], keyword_extraction=False, **kwargs
) -> str:
    keyword_extraction = kwargs.pop("keyword_extraction", None)
    if keyword_extraction:
        kwargs["response_format"] = GPTKeywordExtractionFormat
    return await openai_complete_if_cache(
        "gpt-4o",
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        **kwargs,
    )


async def gpt_4o_mini_complete(
    prompt, system_prompt=None, history_messages=[], keyword_extraction=False, **kwargs
) -> str:
    keyword_extraction = kwargs.pop("keyword_extraction", None)
    if keyword_extraction:
        kwargs["response_format"] = GPTKeywordExtractionFormat
    return await openai_complete_if_cache(
        "gpt-4o-mini",
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        **kwargs,
    )


async def nvidia_openai_complete(
    prompt, system_prompt=None, history_messages=[], keyword_extraction=False, **kwargs
) -> str:
    keyword_extraction = kwargs.pop("keyword_extraction", None)
    result = await openai_complete_if_cache(
        "nvidia/llama-3.1-nemotron-70b-instruct",  # context length 128k
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        base_url="https://integrate.api.nvidia.com/v1",
        **kwargs,
    )
    if keyword_extraction:  # TODO: use JSON API
        return locate_json_string_body_from_string(result)
    return result


async def openrouter_openai_complete(
    prompt,
    system_prompt=None,
    history_messages=[],
    keyword_extraction=False,
    api_key: str = None,
    **kwargs,
) -> str:
    if api_key:
        os.environ["OPENROUTER_API_KEY"] = api_key

    keyword_extraction = kwargs.pop("keyword_extraction", None)
    result = await openai_complete_if_cache(
        "google/gemini-2.0-flash-001",  # change accordingly
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
        **kwargs,
    )
    if keyword_extraction:  # TODO: use JSON API
        return locate_json_string_body_from_string(result)
    return result


@lru_cache
def _get_tokenizer(emb_model: str) -> AutoTokenizer:
    logger.info("Loading tokenizer for %s", emb_model)
    return AutoTokenizer.from_pretrained(
        emb_model,
        use_fast=True,
        trust_remote_code=True,
    )


def crop_text_to_max_tokens(
    text: str,
    emb_model: str = settings.openai_emb_model,
    max_tokens: int | None = None,
) -> str:
    if "openai" in settings.openai_emb_api_base:
        tok = tiktoken.encoding_for_model(emb_model)
        max_tokens = max_tokens or 8192
        n_special_tokens = len(tok.special_tokens_set)
        ids = tok.encode(text)
        max_tokens -= n_special_tokens
        if len(ids) > max_tokens:
            logger.info("Cropping text from %d to %d tokens", len(ids), max_tokens)
            ids = ids[:max_tokens]
        return tok.decode(ids)
    else:
        tok = _get_tokenizer(emb_model)
        max_tokens = max_tokens or tok.model_max_length
        # NOTE: Hard coded because tokenizer shows 512 tokens but it's 256
        if emb_model == "sentence-transformers/all-MiniLM-L6-v2":
            max_tokens = 256
        n_special_tokens = tok.num_special_tokens_to_add(pair=False)
        ids = tok.encode(
            text,
            truncation=True,
            add_special_tokens=False,
        )
        max_tokens -= n_special_tokens
        if len(ids) > max_tokens:
            logger.info("Cropping text from %d to %d tokens", len(ids), max_tokens)
            ids = ids[:max_tokens]
        return tok.decode(ids, skip_special_tokens=True)


@wrap_embedding_func_with_attrs(
    embedding_dim=int(_get_setting("openai_embedding_dim", "1536") or 1536),
    max_token_size=int(_get_setting("openai_embedding_max_tokens", "8192") or 8192),
)
@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=4, max=60),
    retry=retry_if_exception_type(
        (RateLimitError, APIConnectionError, APITimeoutError)
    ),
)
async def openai_embed(
    texts: list[str],
    model: str | None = None,
    base_url: str = None,
    api_key: str = None,
) -> np.ndarray:
    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key
    api_key = (
        api_key or settings.openai_api_key
    )
    base_url = (
        base_url
        or settings.openai_emb_api_base
    )
    model = (
        model
        or settings.openai_emb_model
    )
    openai_async_client = AsyncOpenAI(
        api_key=api_key,
        base_url=base_url,
        http_client=(
            httpx.AsyncClient(proxy=os.getenv("PROXY_URL"))
            if os.getenv("OPENAI_USE_PROXY") == "1"
            else None
        ),
    )
    input_texts = [crop_text_to_max_tokens(t, model) for t in texts]
    response = await openai_async_client.embeddings.create(
        model=model,
        input=input_texts,
        encoding_format="float",
    )
    return np.array([dp.embedding for dp in response.data])
