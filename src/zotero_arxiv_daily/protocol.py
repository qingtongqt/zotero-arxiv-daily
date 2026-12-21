from dataclasses import dataclass
from typing import Optional, TypeVar
from datetime import datetime
import re
import time
import httpx
import tiktoken
from openai import OpenAI
from loguru import logger
import json
RawPaperItem = TypeVar('RawPaperItem')


ANTHROPIC_MAX_RETRIES = 2
# 408 timeout, 409 conflict, 429 rate limit, 5xx server errors (529 = Anthropic overloaded).
_ANTHROPIC_RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504, 529}


def _anthropic_retry_delay(attempt: int, response=None) -> float:
    """Exponential backoff (1s, 2s, ...), honoring a numeric Retry-After header when present."""
    if response is not None:
        retry_after = response.headers.get("retry-after")
        if retry_after:
            try:
                return min(max(float(retry_after), 0.0), 60.0)
            except ValueError:
                pass
    return min(2.0 ** attempt, 30.0)


def _request_anthropic(
    openai_client: OpenAI,
    generation_kwargs: dict,
    messages: list[dict],
    use_bearer: bool = False,
) -> str:
    """Call an Anthropic /v1/messages endpoint using either x-api-key or Bearer auth."""
    base_url = str(getattr(openai_client, "base_url", "") or "https://api.anthropic.com").rstrip("/")
    endpoint = f"{base_url}/messages" if base_url.endswith("/v1") else f"{base_url}/v1/messages"

    system_parts = [m["content"] for m in messages if m.get("role") == "system" and m.get("content")]
    chat_messages = [
        {"role": m["role"], "content": m["content"]}
        for m in messages
        if m.get("role") != "system"
    ]

    payload = {"messages": chat_messages, **generation_kwargs}
    payload.setdefault("max_tokens", 4096)
    if system_parts:
        payload["system"] = "\n\n".join(system_parts)

    api_key = getattr(openai_client, "api_key", "") or ""
    headers = {
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    if use_bearer:
        headers["authorization"] = f"Bearer {api_key}"
    else:
        headers["x-api-key"] = api_key

    for attempt in range(ANTHROPIC_MAX_RETRIES + 1):
        try:
            response = httpx.post(endpoint, json=payload, headers=headers, timeout=60.0)
        except httpx.TransportError as e:
            if attempt >= ANTHROPIC_MAX_RETRIES:
                raise
            delay = _anthropic_retry_delay(attempt)
            logger.debug(f"Anthropic request failed ({e!r}); retrying in {delay:.1f}s")
            time.sleep(delay)
            continue

        if response.status_code in _ANTHROPIC_RETRYABLE_STATUS and attempt < ANTHROPIC_MAX_RETRIES:
            delay = _anthropic_retry_delay(attempt, response)
            logger.debug(f"Anthropic request returned HTTP {response.status_code}; retrying in {delay:.1f}s")
            time.sleep(delay)
            continue

        response.raise_for_status()
        data = response.json()
        return "".join(
            block.get("text", "")
            for block in data.get("content", [])
            if block.get("type") == "text"
        )


def _request_llm(openai_client: OpenAI, llm_params: dict, messages: list[dict]) -> str:
    api_mode = llm_params.get("api_mode", "chat_completion")
    generation_kwargs = dict(llm_params.get("generation_kwargs", {}))

    if api_mode == "chat_completion":
        # Hydra merges custom settings with the max_tokens default from base.yaml.
        if "max_completion_tokens" in generation_kwargs:
            generation_kwargs.pop("max_tokens", None)
        response = openai_client.chat.completions.create(
            messages=messages,
            **generation_kwargs,
        )
        return response.choices[0].message.content

    if api_mode == "response":
        max_tokens = generation_kwargs.pop("max_tokens", None)
        if max_tokens is not None and "max_output_tokens" not in generation_kwargs:
            generation_kwargs["max_output_tokens"] = max_tokens
        response = openai_client.responses.create(
            input=messages,
            **generation_kwargs,
        )
        return response.output_text

    if api_mode in ("anthropic", "anthropic_bearer"):
        return _request_anthropic(
            openai_client,
            generation_kwargs,
            messages,
            use_bearer=(api_mode == "anthropic_bearer"),
        )

    raise ValueError(
        f"Unsupported llm.api_mode: {api_mode}. "
        "Expected 'chat_completion', 'response', 'anthropic', or 'anthropic_bearer'."
    )


@dataclass
class Paper:
    source: str
    title: str
    authors: list[str]
    abstract: str
    url: str
    pdf_url: Optional[str] = None
    full_text: Optional[str] = None
    tldr: Optional[str] = None
    affiliations: Optional[list[str]] = None
    score: Optional[float] = None

    def _generate_tldr_with_llm(self, openai_client:OpenAI,llm_params:dict) -> str:
        lang = llm_params.get('language', 'English')
        prompt = (
            f"Based on the paper below, answer these three questions concisely in {lang}:\n"
            "Motivation: What problem does the paper address, and why does it matter?\n"
            "Core Idea: What is the key insight behind the approach?\n"
            "Method: How do the authors put this idea into practice?\n\n"
        )
        if self.title:
            prompt += f"Title:\n {self.title}\n\n"

        if self.abstract:
            prompt += f"Abstract: {self.abstract}\n\n"

        if self.full_text:
            prompt += f"Preview of main content:\n {self.full_text}\n\n"

        if not self.full_text and not self.abstract:
            logger.warning(f"Neither full text nor abstract is provided for {self.url}")
            return "Failed to generate TLDR. Neither full text nor abstract is provided"
        
        # use gpt-4o tokenizer for estimation
        enc = tiktoken.encoding_for_model("gpt-4o")
        prompt_tokens = enc.encode(prompt)
        prompt_tokens = prompt_tokens[:4000]  # truncate to 4000 tokens
        prompt = enc.decode(prompt_tokens)
        
        tldr = _request_llm(
            openai_client,
            llm_params,
            [
                {
                    "role": "system",
                    "content": f"You are an assistant who perfectly summarizes scientific paper, and gives the core idea of the paper to the user. Your answer should be in {lang}.",
                },
                {"role": "user", "content": prompt},
            ],
        )
        return tldr
    
    def generate_tldr(self, openai_client:OpenAI,llm_params:dict) -> str:
        try:
            tldr = self._generate_tldr_with_llm(openai_client,llm_params)
            self.tldr = tldr
            return tldr
        except Exception as e:
            logger.warning(f"Failed to generate tldr of {self.url}: {e}")
            tldr = self.abstract
            self.tldr = tldr
            return tldr

    def _generate_affiliations_with_llm(self, openai_client:OpenAI,llm_params:dict) -> Optional[list[str]]:
        if self.full_text is not None:
            prompt = f"Given the beginning of a paper, extract the affiliations of the authors in a python list format, which is sorted by the author order. If there is no affiliation found, return an empty list '[]':\n\n{self.full_text}"
            # use gpt-4o tokenizer for estimation
            enc = tiktoken.encoding_for_model("gpt-4o")
            prompt_tokens = enc.encode(prompt)
            prompt_tokens = prompt_tokens[:2000]  # truncate to 2000 tokens
            prompt = enc.decode(prompt_tokens)
            affiliations = _request_llm(
                openai_client,
                llm_params,
                [
                    {
                        "role": "system",
                        "content": "You are an assistant who perfectly extracts affiliations of authors from a paper. You should return a python list of affiliations sorted by the author order, like [\"TsingHua University\",\"Peking University\"]. If an affiliation is consisted of multi-level affiliations, like 'Department of Computer Science, TsingHua University', you should return the top-level affiliation 'TsingHua University' only. Do not contain duplicated affiliations. If there is no affiliation found, you should return an empty list [ ]. You should only return the final list of affiliations, and do not return any intermediate results.",
                    },
                    {"role": "user", "content": prompt},
                ],
            )

            affiliations = re.search(r'\[.*?\]', affiliations, flags=re.DOTALL).group(0)
            affiliations = json.loads(affiliations)
            affiliations = list(set(affiliations))
            affiliations = [str(a) for a in affiliations]

            return affiliations
    
    def generate_affiliations(self, openai_client:OpenAI,llm_params:dict) -> Optional[list[str]]:
        try:
            affiliations = self._generate_affiliations_with_llm(openai_client,llm_params)
            self.affiliations = affiliations
            return affiliations
        except Exception as e:
            logger.warning(f"Failed to generate affiliations of {self.url}: {e}")
            self.affiliations = None
            return None
@dataclass
class CorpusPaper:
    title: str
    abstract: str
    added_date: datetime
    paths: list[str]