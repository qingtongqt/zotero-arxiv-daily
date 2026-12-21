"""Tests for zotero_arxiv_daily.protocol: Paper.generate_tldr, Paper.generate_affiliations."""

import pytest

from tests.canned_responses import make_sample_paper, make_stub_openai_client
from zotero_arxiv_daily.protocol import _request_llm


@pytest.fixture()
def llm_params():
    return {
        "api_mode": "chat_completion",
        "language": "English",
        "generation_kwargs": {"model": "gpt-4o-mini", "max_tokens": 16384},
    }


# ---------------------------------------------------------------------------
# generate_tldr
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("api_mode", ["chat_completion", "response"])
def test_tldr_returns_response(llm_params, api_mode):
    llm_params["api_mode"] = api_mode
    client = make_stub_openai_client()
    paper = make_sample_paper()
    result = paper.generate_tldr(client, llm_params)
    assert result == "Hello! How can I assist you today?"
    assert paper.tldr == result


def test_tldr_without_abstract_or_fulltext(llm_params):
    client = make_stub_openai_client()
    paper = make_sample_paper(abstract="", full_text=None)
    result = paper.generate_tldr(client, llm_params)
    assert "Failed to generate TLDR" in result


def test_tldr_falls_back_to_abstract_on_error(llm_params):
    paper = make_sample_paper()

    # Client whose create() raises
    from types import SimpleNamespace

    broken_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **kw: (_ for _ in ()).throw(RuntimeError("API down")))
        )
    )
    result = paper.generate_tldr(broken_client, llm_params)
    assert result == paper.abstract


def test_tldr_truncates_long_prompt(llm_params):
    client = make_stub_openai_client()
    paper = make_sample_paper(full_text="word " * 10000)
    result = paper.generate_tldr(client, llm_params)
    assert result is not None


@pytest.mark.parametrize("use_completion_limit", [False, True])
def test_chat_sends_only_one_token_limit(llm_params, use_completion_limit):
    client = make_stub_openai_client()
    create = client.chat.completions.create
    received = {}

    def capture(**kwargs):
        received.update(kwargs)
        return create(**kwargs)

    client.chat.completions.create = capture
    kwargs = llm_params["generation_kwargs"]
    if use_completion_limit:
        kwargs.update(max_completion_tokens=2048, reasoning_effort="low")
    original = kwargs.copy()

    _request_llm(client, llm_params, [])

    if use_completion_limit:
        assert "max_tokens" not in received
        assert received["max_completion_tokens"] == 2048
        assert received["reasoning_effort"] == "low"
    else:
        assert received["max_tokens"] == 16384
        assert "max_completion_tokens" not in received
    assert kwargs == original


def test_response_mode_maps_max_tokens(llm_params):
    from types import SimpleNamespace

    received_kwargs = {}

    def create_response(**kwargs):
        received_kwargs.update(kwargs)
        return SimpleNamespace(output_text="Summary")

    client = SimpleNamespace(
        responses=SimpleNamespace(create=create_response),
    )
    llm_params["api_mode"] = "response"
    paper = make_sample_paper()

    assert paper.generate_tldr(client, llm_params) == "Summary"
    assert received_kwargs["max_output_tokens"] == 16384
    assert "max_tokens" not in received_kwargs


def test_invalid_api_mode_falls_back_to_abstract(llm_params):
    llm_params["api_mode"] = "invalid"
    paper = make_sample_paper()

    assert paper.generate_tldr(make_stub_openai_client(), llm_params) == paper.abstract


def _anthropic_ok_response(text="Anthropic summary", status_code=200, headers=None):
    from types import SimpleNamespace
    import httpx

    def raise_for_status():
        if status_code >= 400:
            request = httpx.Request("POST", "https://example.invalid/v1/messages")
            raise httpx.HTTPStatusError(
                f"HTTP {status_code}", request=request, response=httpx.Response(status_code, request=request)
            )

    return SimpleNamespace(
        status_code=status_code,
        headers=headers or {},
        raise_for_status=raise_for_status,
        json=lambda: {"content": [{"type": "text", "text": text}]},
    )


@pytest.fixture()
def no_sleep(monkeypatch):
    import time

    sleeps = []
    monkeypatch.setattr(time, "sleep", lambda s: sleeps.append(s))
    return sleeps


@pytest.mark.parametrize(
    ("api_mode", "base_url", "expected_url", "expected_header"),
    [
        ("anthropic", "https://api.anthropic.com/v1/", "https://api.anthropic.com/v1/messages", ("x-api-key", "sk-ant-test")),
        ("anthropic_bearer", "https://cf.api.fan", "https://cf.api.fan/v1/messages", ("authorization", "Bearer sk-ant-test")),
    ],
)
def test_anthropic_modes_request_messages_endpoint(
    llm_params, monkeypatch, api_mode, base_url, expected_url, expected_header
):
    from types import SimpleNamespace
    import httpx

    captured = {}

    def fake_post(url, json=None, headers=None, timeout=None):
        captured["url"] = url
        captured["json"] = json
        captured["headers"] = headers
        return _anthropic_ok_response()

    monkeypatch.setattr(httpx, "post", fake_post)
    client = SimpleNamespace(api_key="sk-ant-test", base_url=base_url)
    llm_params["api_mode"] = api_mode
    llm_params["generation_kwargs"]["model"] = "claude-haiku-4-5"
    paper = make_sample_paper()

    assert paper.generate_tldr(client, llm_params) == "Anthropic summary"
    assert captured["url"] == expected_url
    header_key, header_val = expected_header
    assert captured["headers"][header_key] == header_val
    assert captured["headers"]["anthropic-version"] == "2023-06-01"
    assert "system" in captured["json"]
    assert all(m["role"] != "system" for m in captured["json"]["messages"])


def test_anthropic_retries_on_retryable_status(llm_params, monkeypatch, no_sleep):
    from types import SimpleNamespace
    import httpx

    responses = [
        _anthropic_ok_response(status_code=529),
        _anthropic_ok_response(status_code=429, headers={"retry-after": "3"}),
        _anthropic_ok_response("third time lucky"),
    ]
    monkeypatch.setattr(httpx, "post", lambda *a, **kw: responses.pop(0))
    client = SimpleNamespace(api_key="k", base_url="https://api.anthropic.com/v1")
    llm_params["api_mode"] = "anthropic"

    assert make_sample_paper().generate_tldr(client, llm_params) == "third time lucky"
    assert responses == []
    assert no_sleep == [1.0, 3.0]


def test_anthropic_retries_on_transport_error(llm_params, monkeypatch, no_sleep):
    from types import SimpleNamespace
    import httpx

    calls = []

    def flaky_post(*a, **kw):
        calls.append(1)
        if len(calls) == 1:
            raise httpx.ReadTimeout("timed out")
        return _anthropic_ok_response("recovered")

    monkeypatch.setattr(httpx, "post", flaky_post)
    client = SimpleNamespace(api_key="k", base_url="https://api.anthropic.com")
    llm_params["api_mode"] = "anthropic"

    assert make_sample_paper().generate_tldr(client, llm_params) == "recovered"
    assert len(calls) == 2


def test_anthropic_gives_up_after_max_retries(llm_params, monkeypatch, no_sleep):
    from types import SimpleNamespace
    import httpx

    calls = []

    def always_503(*a, **kw):
        calls.append(1)
        return _anthropic_ok_response(status_code=503)

    monkeypatch.setattr(httpx, "post", always_503)
    client = SimpleNamespace(api_key="k", base_url="https://api.anthropic.com")
    llm_params["api_mode"] = "anthropic"
    paper = make_sample_paper()

    # generate_tldr swallows the error and falls back to the abstract
    assert paper.generate_tldr(client, llm_params) == paper.abstract
    assert len(calls) == 3  # 1 attempt + ANTHROPIC_MAX_RETRIES


def test_anthropic_does_not_retry_client_errors(llm_params, monkeypatch, no_sleep):
    from types import SimpleNamespace
    import httpx

    calls = []

    def unauthorized(*a, **kw):
        calls.append(1)
        return _anthropic_ok_response(status_code=401)

    monkeypatch.setattr(httpx, "post", unauthorized)
    client = SimpleNamespace(api_key="bad", base_url="https://api.anthropic.com")
    llm_params["api_mode"] = "anthropic"
    paper = make_sample_paper()

    assert paper.generate_tldr(client, llm_params) == paper.abstract
    assert len(calls) == 1
    assert no_sleep == []


# ---------------------------------------------------------------------------
# generate_affiliations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("api_mode", ["chat_completion", "response"])
def test_affiliations_returns_parsed_list(llm_params, api_mode):
    llm_params["api_mode"] = api_mode
    client = make_stub_openai_client()
    paper = make_sample_paper()
    result = paper.generate_affiliations(client, llm_params)
    assert isinstance(result, list)
    assert "TsingHua University" in result
    assert "Peking University" in result


def test_affiliations_none_without_fulltext(llm_params):
    client = make_stub_openai_client()
    paper = make_sample_paper(full_text=None)
    result = paper.generate_affiliations(client, llm_params)
    assert result is None


def test_affiliations_deduplicates(llm_params):
    """The stub returns two distinct affiliations, so no dedup needed.
    But confirm the set() dedup in the code doesn't break anything.
    """
    client = make_stub_openai_client()
    paper = make_sample_paper()
    result = paper.generate_affiliations(client, llm_params)
    assert len(result) == len(set(result))


def test_affiliations_malformed_llm_output(llm_params):
    """LLM returns affiliations without JSON brackets. Should fall back gracefully."""
    from types import SimpleNamespace

    def create_no_brackets(**kwargs):
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="TsingHua University, Peking University"),
                )
            ]
        )

    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=create_no_brackets)
        )
    )
    paper = make_sample_paper()
    result = paper.generate_affiliations(client, llm_params)
    # re.search for [...] will fail -> AttributeError -> caught -> returns None
    assert result is None


def test_affiliations_error_returns_none(llm_params):
    from types import SimpleNamespace

    broken_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **kw: (_ for _ in ()).throw(RuntimeError("boom")))
        )
    )
    paper = make_sample_paper()
    result = paper.generate_affiliations(broken_client, llm_params)
    assert result is None
    assert paper.affiliations is None
