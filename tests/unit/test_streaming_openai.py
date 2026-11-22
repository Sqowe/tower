
# -*- coding: utf-8 -*-

"""
Unit tests for streaming_openai module.

Tests for:
- stream_kiro_to_openai() generator
- stream_kiro_to_openai_internal() generator
- stream_with_first_token_retry() function
- collect_stream_response() function
"""

import pytest
import json
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

from kiro.streaming_openai import (
    stream_kiro_to_openai,
    stream_kiro_to_openai_internal,
    stream_with_first_token_retry,
    collect_stream_response,
    FirstTokenTimeoutError,
)
from kiro.streaming_core import KiroEvent


# ==================================================================================================
# Fixtures
# ==================================================================================================

@pytest.fixture
def mock_model_cache():
    """Mock for ModelInfoCache."""
    cache = MagicMock()
    cache.get_max_input_tokens.return_value = 200000
    return cache


@pytest.fixture
def mock_auth_manager():
    """Mock for KiroAuthManager."""
    manager = MagicMock()
    return manager


@pytest.fixture
def mock_http_client():
    """Mock for httpx.AsyncClient."""
    client = AsyncMock()
    return client


@pytest.fixture
def mock_response():
    """Mock for httpx.Response."""
    response = AsyncMock()
    response.status_code = 200
    response.aclose = AsyncMock()
    return response


# ==================================================================================================
# Tests for stream_kiro_to_openai()
# ==================================================================================================

class TestStreamKiroToOpenai:
    """Tests for stream_kiro_to_openai() generator."""
    
    @pytest.mark.asyncio
    async def test_yields_content_chunks(self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager):
        """
        What it does: Yields content chunks in OpenAI format.
        Goal: Verify content streaming.
        """
        print("Setup: Mock stream with content events...")
        
        async def mock_parse_kiro_stream(*args, **kwargs):
            yield KiroEvent(type="content", content="Hello")
            yield KiroEvent(type="content", content=" World")
        
        print("Action: Streaming to OpenAI format...")
        chunks = []
        
        with patch('kiro.streaming_openai.parse_kiro_stream', mock_parse_kiro_stream):
            with patch('kiro.streaming_openai.parse_bracket_tool_calls', return_value=[]):
                async for chunk in stream_kiro_to_openai(
                    mock_http_client, mock_response, "claude-sonnet-4",
                    mock_model_cache, mock_auth_manager
                ):
                    chunks.append(chunk)
        
        print(f"Received {len(chunks)} chunks")
        
        # Should have content chunks
        content_chunks = [c for c in chunks if "content" in c and '"Hello"' in c or '" World"' in c]
        assert len(content_chunks) >= 2
        print("✓ Content chunks yielded correctly")
    
    @pytest.mark.asyncio
    async def test_first_chunk_has_role(self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager):
        """
        What it does: First chunk includes role: assistant.
        Goal: Verify OpenAI streaming protocol.
        """
        print("Setup: Mock stream with content...")
        
        async def mock_parse_kiro_stream(*args, **kwargs):
            yield KiroEvent(type="content", content="Hello")
        
        print("Action: Streaming to OpenAI format...")
        chunks = []
        
        with patch('kiro.streaming_openai.parse_kiro_stream', mock_parse_kiro_stream):
            with patch('kiro.streaming_openai.parse_bracket_tool_calls', return_value=[]):
                async for chunk in stream_kiro_to_openai(
                    mock_http_client, mock_response, "claude-sonnet-4",
                    mock_model_cache, mock_auth_manager
                ):
                    chunks.append(chunk)
        
        print(f"Received {len(chunks)} chunks")
        
        # First content chunk should have role
        first_content_chunk = [c for c in chunks if '"content"' in c and '"Hello"' in c][0]
        assert '"role": "assistant"' in first_content_chunk
        print("✓ First chunk has role: assistant")
    
    @pytest.mark.asyncio
    async def test_yields_done_at_end(self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager):
        """
        What it does: Yields [DONE] at end of stream.
        Goal: Verify stream termination.
        """
        print("Setup: Mock stream with content...")
        
        async def mock_parse_kiro_stream(*args, **kwargs):
            yield KiroEvent(type="content", content="Hello")
        
        print("Action: Streaming to OpenAI format...")
        chunks = []
        
        with patch('kiro.streaming_openai.parse_kiro_stream', mock_parse_kiro_stream):
            with patch('kiro.streaming_openai.parse_bracket_tool_calls', return_value=[]):
                async for chunk in stream_kiro_to_openai(
                    mock_http_client, mock_response, "claude-sonnet-4",
                    mock_model_cache, mock_auth_manager
                ):
                    chunks.append(chunk)
        
        print(f"Received {len(chunks)} chunks")
        
        # Last chunk should be [DONE]
        assert chunks[-1] == "data: [DONE]\n\n"
        print("✓ [DONE] yielded at end")
    
    @pytest.mark.asyncio
    async def test_yields_final_chunk_with_usage(self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager):
        """
        What it does: Yields final chunk with usage info.
        Goal: Verify usage is included.
        """
        print("Setup: Mock stream with content...")
        
        async def mock_parse_kiro_stream(*args, **kwargs):
            yield KiroEvent(type="content", content="Hello")
            yield KiroEvent(type="context_usage", context_usage_percentage=5.0)
        
        print("Action: Streaming to OpenAI format...")
        chunks = []
        
        with patch('kiro.streaming_openai.parse_kiro_stream', mock_parse_kiro_stream):
            with patch('kiro.streaming_openai.parse_bracket_tool_calls', return_value=[]):
                async for chunk in stream_kiro_to_openai(
                    mock_http_client, mock_response, "claude-sonnet-4",
                    mock_model_cache, mock_auth_manager
                ):
                    chunks.append(chunk)
        
        print(f"Received {len(chunks)} chunks")
        
        # Should have chunk with usage before [DONE]
        usage_chunks = [c for c in chunks if '"usage"' in c]
        assert len(usage_chunks) >= 1
        print("✓ Final chunk with usage yielded")
    
    @pytest.mark.asyncio
    async def test_yields_tool_calls_chunk(self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager):
        """
        What it does: Yields tool_calls chunk when tools present.
        Goal: Verify tool call streaming.
        """
        print("Setup: Mock stream with tool call...")
        
        tool_use_data = {
            "id": "call_123",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "Moscow"}'}
        }
        
        async def mock_parse_kiro_stream(*args, **kwargs):
            yield KiroEvent(type="content", content="Let me check")
            yield KiroEvent(type="tool_use", tool_use=tool_use_data)
        
        print("Action: Streaming to OpenAI format...")
        chunks = []
        
        with patch('kiro.streaming_openai.parse_kiro_stream', mock_parse_kiro_stream):
            with patch('kiro.streaming_openai.parse_bracket_tool_calls', return_value=[]):
                async for chunk in stream_kiro_to_openai(
                    mock_http_client, mock_response, "claude-sonnet-4",
                    mock_model_cache, mock_auth_manager
                ):
                    chunks.append(chunk)
        
        print(f"Received {len(chunks)} chunks")
        
        # Should have tool_calls chunk
        tool_chunks = [c for c in chunks if '"tool_calls"' in c]
        assert len(tool_chunks) >= 1
        assert "get_weather" in tool_chunks[0]
        print("✓ Tool calls chunk yielded")
    
    @pytest.mark.asyncio
    async def test_tool_calls_have_index(self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager):
        """
        What it does: Tool calls have index field.
        Goal: Verify OpenAI streaming spec compliance.
        """
        print("Setup: Mock stream with multiple tool calls...")
        
        async def mock_parse_kiro_stream(*args, **kwargs):
            yield KiroEvent(type="tool_use", tool_use={
                "id": "call_1", "type": "function",
                "function": {"name": "func1", "arguments": "{}"}
            })
            yield KiroEvent(type="tool_use", tool_use={
                "id": "call_2", "type": "function",
                "function": {"name": "func2", "arguments": "{}"}
            })
        
        print("Action: Streaming to OpenAI format...")
        chunks = []
        
        with patch('kiro.streaming_openai.parse_kiro_stream', mock_parse_kiro_stream):
            with patch('kiro.streaming_openai.parse_bracket_tool_calls', return_value=[]):
                async for chunk in stream_kiro_to_openai(
                    mock_http_client, mock_response, "claude-sonnet-4",
                    mock_model_cache, mock_auth_manager
                ):
                    chunks.append(chunk)
        
        print(f"Received {len(chunks)} chunks")
        
        # Find tool_calls chunk and verify indices
        tool_chunks = [c for c in chunks if '"tool_calls"' in c]
        assert len(tool_chunks) >= 1
        
        # Parse and check indices
        for chunk in tool_chunks:
            if chunk.startswith("data: "):
                json_str = chunk[6:].strip()
                if json_str != "[DONE]":
                    data = json.loads(json_str)
                    if "choices" in data and data["choices"]:
                        delta = data["choices"][0].get("delta", {})
                        if "tool_calls" in delta:
                            for tc in delta["tool_calls"]:
                                assert "index" in tc
        
        print("✓ Tool calls have index field")
    
    @pytest.mark.asyncio
    async def test_finish_reason_is_tool_calls_when_tools_present(self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager):
        """
        What it does: Sets finish_reason to tool_calls when tools present.
        Goal: Verify correct finish reason.
        """
        print("Setup: Mock stream with tool call...")
        
        async def mock_parse_kiro_stream(*args, **kwargs):
            yield KiroEvent(type="tool_use", tool_use={
                "id": "call_1", "type": "function",
                "function": {"name": "func1", "arguments": "{}"}
            })
        
        print("Action: Streaming to OpenAI format...")
        chunks = []
        
        with patch('kiro.streaming_openai.parse_kiro_stream', mock_parse_kiro_stream):
            with patch('kiro.streaming_openai.parse_bracket_tool_calls', return_value=[]):
                async for chunk in stream_kiro_to_openai(
                    mock_http_client, mock_response, "claude-sonnet-4",
                    mock_model_cache, mock_auth_manager
                ):
                    chunks.append(chunk)
        
        print(f"Received {len(chunks)} chunks")
        
        # Final chunk before [DONE] should have finish_reason: tool_calls
        final_chunk = chunks[-2]  # Before [DONE]
        assert '"finish_reason": "tool_calls"' in final_chunk
        print("✓ finish_reason is tool_calls")
    
    @pytest.mark.asyncio
    async def test_finish_reason_is_stop_without_tools(self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager):
        """
        What it does: Sets finish_reason to stop without tools.
        Goal: Verify correct finish reason.
        """
        print("Setup: Mock stream without tool calls...")
        
        async def mock_parse_kiro_stream(*args, **kwargs):
            yield KiroEvent(type="content", content="Hello")
            yield KiroEvent(type="usage", usage={"inputTokenCount": 10, "outputTokenCount": 1})
        
        print("Action: Streaming to OpenAI format...")
        chunks = []
        
        with patch('kiro.streaming_openai.parse_kiro_stream', mock_parse_kiro_stream):
            with patch('kiro.streaming_openai.parse_bracket_tool_calls', return_value=[]):
                async for chunk in stream_kiro_to_openai(
                    mock_http_client, mock_response, "claude-sonnet-4",
                    mock_model_cache, mock_auth_manager
                ):
                    chunks.append(chunk)
        
        print(f"Received {len(chunks)} chunks")
        
        # Final chunk before [DONE] should have finish_reason: stop
        final_chunk = chunks[-2]  # Before [DONE]
        assert '"finish_reason": "stop"' in final_chunk
        print("✓ finish_reason is stop")
    
    @pytest.mark.asyncio
    async def test_closes_response_on_completion(self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager):
        """
        What it does: Closes response on completion.
        Goal: Verify resource cleanup.
        """
        print("Setup: Mock stream...")
        
        async def mock_parse_kiro_stream(*args, **kwargs):
            yield KiroEvent(type="content", content="Hello")
        
        print("Action: Streaming to OpenAI format...")
        
        with patch('kiro.streaming_openai.parse_kiro_stream', mock_parse_kiro_stream):
            with patch('kiro.streaming_openai.parse_bracket_tool_calls', return_value=[]):
                async for chunk in stream_kiro_to_openai(
                    mock_http_client, mock_response, "claude-sonnet-4",
                    mock_model_cache, mock_auth_manager
                ):
                    pass
        
        print("Check: response.aclose() should be called...")
        mock_response.aclose.assert_called()
        print("✓ Response closed on completion")
    
    @pytest.mark.asyncio
    async def test_closes_response_on_error(self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager):
        """
        What it does: Closes response on error.
        Goal: Verify resource cleanup on error.
        """
        print("Setup: Mock stream that raises error...")
        
        async def mock_parse_kiro_stream(*args, **kwargs):
            yield KiroEvent(type="content", content="Hello")
            raise RuntimeError("Test error")
        
        print("Action: Streaming to OpenAI format with error...")
        
        with patch('kiro.streaming_openai.parse_kiro_stream', mock_parse_kiro_stream):
            with patch('kiro.streaming_openai.parse_bracket_tool_calls', return_value=[]):
                try:
                    async for chunk in stream_kiro_to_openai(
                        mock_http_client, mock_response, "claude-sonnet-4",
                        mock_model_cache, mock_auth_manager
                    ):
                        pass
                except RuntimeError:
                    pass
        
        print("Check: response.aclose() should be called...")
        mock_response.aclose.assert_called()
        print("✓ Response closed on error")


# ==================================================================================================
# Tests for thinking content handling
# ==================================================================================================

class TestStreamingOpenaiThinkingContent:
    """Tests for thinking content handling in OpenAI streaming."""
    
    @pytest.mark.asyncio
    async def test_yields_thinking_as_reasoning_content(self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager):
        """
        What it does: Yields thinking as reasoning_content when configured.
        Goal: Verify thinking content handling.
        """
        print("Setup: Mock stream with thinking content...")
        
        async def mock_parse_kiro_stream(*args, **kwargs):
            yield KiroEvent(type="thinking", thinking_content="Let me think...")
            yield KiroEvent(type="content", content="Here is my answer")
        
        print("Action: Streaming to OpenAI format with reasoning mode...")
        chunks = []
        
        with patch('kiro.streaming_openai.parse_kiro_stream', mock_parse_kiro_stream):
            with patch('kiro.streaming_openai.parse_bracket_tool_calls', return_value=[]):
                with patch('kiro.streaming_openai.FAKE_REASONING_HANDLING', 'as_reasoning_content'):
                    async for chunk in stream_kiro_to_openai(
                        mock_http_client, mock_response, "claude-sonnet-4",
                        mock_model_cache, mock_auth_manager
                    ):
                        chunks.append(chunk)
        
        print(f"Received {len(chunks)} chunks")
        
        # Should have reasoning_content
        reasoning_chunks = [c for c in chunks if '"reasoning_content"' in c]
        assert len(reasoning_chunks) >= 1
        assert "Let me think" in reasoning_chunks[0]
        print("✓ Thinking yielded as reasoning_content")
    
    @pytest.mark.asyncio
    async def test_yields_thinking_as_content_when_configured(self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager):
        """
        What it does: Yields thinking as content when configured.
        Goal: Verify thinking content handling.
        """
        print("Setup: Mock stream with thinking content...")
        
        async def mock_parse_kiro_stream(*args, **kwargs):
            yield KiroEvent(type="thinking", thinking_content="Let me think...")
            yield KiroEvent(type="content", content="Here is my answer")
        
        print("Action: Streaming to OpenAI format with content mode...")
        chunks = []
        
        with patch('kiro.streaming_openai.parse_kiro_stream', mock_parse_kiro_stream):
            with patch('kiro.streaming_openai.parse_bracket_tool_calls', return_value=[]):
                with patch('kiro.streaming_openai.FAKE_REASONING_HANDLING', 'include_as_text'):
                    async for chunk in stream_kiro_to_openai(
                        mock_http_client, mock_response, "claude-sonnet-4",
                        mock_model_cache, mock_auth_manager
                    ):
                        chunks.append(chunk)
        
        print(f"Received {len(chunks)} chunks")
        
        # Should have thinking as content
        content_chunks = [c for c in chunks if '"content"' in c and "Let me think" in c]
        assert len(content_chunks) >= 1
        print("✓ Thinking yielded as content")


# ==================================================================================================
# Tests for None protection in tool calls
# ==================================================================================================

class TestStreamingOpenaiNoneProtection:
    """Tests for None protection in tool calls."""
    
    @pytest.mark.asyncio
    async def test_handles_none_function_name(self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager):
        """
        What it does: Handles None in function.name.
        Goal: Verify None is replaced with empty string.
        """
        print("Setup: Mock stream with None function name...")
        
        async def mock_parse_kiro_stream(*args, **kwargs):
            yield KiroEvent(type="tool_use", tool_use={
                "id": "call_1", "type": "function",
                "function": {"name": None, "arguments": "{}"}
            })
        
        print("Action: Streaming to OpenAI format...")
        chunks = []
        
        with patch('kiro.streaming_openai.parse_kiro_stream', mock_parse_kiro_stream):
            with patch('kiro.streaming_openai.parse_bracket_tool_calls', return_value=[]):
                async for chunk in stream_kiro_to_openai(
                    mock_http_client, mock_response, "claude-sonnet-4",
                    mock_model_cache, mock_auth_manager
                ):
                    chunks.append(chunk)
        
        print(f"Received {len(chunks)} chunks")
        
        # Should handle None gracefully
        tool_chunks = [c for c in chunks if '"tool_calls"' in c]
        assert len(tool_chunks) >= 1
        
        # Parse and verify name is empty string
        for chunk in tool_chunks:
            if chunk.startswith("data: "):
                json_str = chunk[6:].strip()
                if json_str != "[DONE]":
                    data = json.loads(json_str)
                    if "choices" in data and data["choices"]:
                        delta = data["choices"][0].get("delta", {})
                        if "tool_calls" in delta:
                            for tc in delta["tool_calls"]:
                                assert tc["function"]["name"] == ""
        
        print("✓ None function name handled")
    
    @pytest.mark.asyncio
    async def test_handles_none_function_arguments(self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager):
        """
        What it does: Handles None in function.arguments.
        Goal: Verify None is replaced with "{}".
        """
        print("Setup: Mock stream with None arguments...")
        
        async def mock_parse_kiro_stream(*args, **kwargs):
            yield KiroEvent(type="tool_use", tool_use={
                "id": "call_1", "type": "function",
                "function": {"name": "func1", "arguments": None}
            })
        
        print("Action: Streaming to OpenAI format...")
        chunks = []
        
        with patch('kiro.streaming_openai.parse_kiro_stream', mock_parse_kiro_stream):
            with patch('kiro.streaming_openai.parse_bracket_tool_calls', return_value=[]):
                async for chunk in stream_kiro_to_openai(
                    mock_http_client, mock_response, "claude-sonnet-4",
                    mock_model_cache, mock_auth_manager
                ):
                    chunks.append(chunk)
        
        print(f"Received {len(chunks)} chunks")
        
        # Should handle None gracefully
        tool_chunks = [c for c in chunks if '"tool_calls"' in c]
        assert len(tool_chunks) >= 1
        
        # Parse and verify arguments is "{}"
        for chunk in tool_chunks:
            if chunk.startswith("data: "):
                json_str = chunk[6:].strip()
                if json_str != "[DONE]":
                    data = json.loads(json_str)
                    if "choices" in data and data["choices"]:
                        delta = data["choices"][0].get("delta", {})
                        if "tool_calls" in delta:
                            for tc in delta["tool_calls"]:
                                assert tc["function"]["arguments"] == "{}"
        
        print("✓ None function arguments handled")
    
    @pytest.mark.asyncio
    async def test_handles_none_function_object(self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager):
        """
        What it does: Handles None function object.
        Goal: Verify None function is handled.
        """
        print("Setup: Mock stream with None function...")
        
        async def mock_parse_kiro_stream(*args, **kwargs):
            yield KiroEvent(type="tool_use", tool_use={
                "id": "call_1", "type": "function",
                "function": None
            })
        
        print("Action: Streaming to OpenAI format...")
        chunks = []
        
        with patch('kiro.streaming_openai.parse_kiro_stream', mock_parse_kiro_stream):
            with patch('kiro.streaming_openai.parse_bracket_tool_calls', return_value=[]):
                async for chunk in stream_kiro_to_openai(
                    mock_http_client, mock_response, "claude-sonnet-4",
                    mock_model_cache, mock_auth_manager
                ):
                    chunks.append(chunk)
        
        print(f"Received {len(chunks)} chunks")
        
        # Should handle None gracefully without error
        assert len(chunks) > 0
        print("✓ None function object handled")


# ==================================================================================================
# Tests for stream_with_first_token_retry()
# ==================================================================================================

class TestStreamWithFirstTokenRetry:
    """Tests for stream_with_first_token_retry() function."""
    
    @pytest.mark.asyncio
    async def test_retries_on_first_token_timeout(self, mock_http_client, mock_model_cache, mock_auth_manager):
        """
        What it does: Retries on first token timeout.
        Goal: Verify retry logic.
        """
        print("Setup: Mock make_request that succeeds on second attempt...")
        
        mock_response = AsyncMock()
        mock_response.status_code = 200
        mock_response.aclose = AsyncMock()
        
        call_count = 0
        
        async def mock_make_request():
            nonlocal call_count
            call_count += 1
            print(f"make_request called (attempt {call_count})")
            return mock_response
        
        # First call raises timeout, second succeeds
        timeout_raised = False
        
        async def mock_parse_kiro_stream_with_retry(*args, **kwargs):
            nonlocal timeout_raised
            if not timeout_raised:
                timeout_raised = True
                raise FirstTokenTimeoutError("Timeout!")
            yield KiroEvent(type="content", content="Success")
        
        print("Action: Running stream_with_first_token_retry...")
        chunks = []
        
        with patch('kiro.streaming_openai.parse_kiro_stream', mock_parse_kiro_stream_with_retry):
            with patch('kiro.streaming_openai.parse_bracket_tool_calls', return_value=[]):
                async for chunk in stream_with_first_token_retry(
                    mock_make_request,
                    mock_http_client,
                    "claude-sonnet-4",
                    mock_model_cache,
                    mock_auth_manager,
                    max_retries=3,
                    first_token_timeout=15
                ):
                    chunks.append(chunk)
        
        print(f"Received {len(chunks)} chunks")
        print(f"make_request was called {call_count} times")
        
        assert call_count == 2
        assert len(chunks) > 0
        print("✓ Retry logic worked correctly")
    
    @pytest.mark.asyncio
    async def test_raises_504_after_all_retries_exhausted(self, mock_http_client, mock_model_cache, mock_auth_manager):
        """
        What it does: Raises 504 after all retries exhausted.
        Goal: Verify error handling.
        """
        from fastapi import HTTPException
        
        print("Setup: Mock make_request that always times out...")
        
        mock_response = AsyncMock()
        mock_response.status_code = 200
        mock_response.aclose = AsyncMock()
        
        call_count = 0
        
        async def mock_make_request():
            nonlocal call_count
            call_count += 1
            return mock_response
        
        async def mock_parse_kiro_stream_always_timeout(*args, **kwargs):
            raise FirstTokenTimeoutError("Timeout!")
            yield  # Make it a generator
        
        max_retries = 3
        
        print(f"Action: Running stream_with_first_token_retry with max_retries={max_retries}...")
        
        with patch('kiro.streaming_openai.parse_kiro_stream', mock_parse_kiro_stream_always_timeout):
            with pytest.raises(HTTPException) as exc_info:
                async for chunk in stream_with_first_token_retry(
                    mock_make_request,
                    mock_http_client,
                    "claude-sonnet-4",
                    mock_model_cache,
                    mock_auth_manager,
                    max_retries=max_retries,
                    first_token_timeout=15
                ):
                    pass
        
        print(f"Caught HTTPException: {exc_info.value.status_code}")
        print(f"make_request was called {call_count} times")
        
        assert exc_info.value.status_code == 504
        assert call_count == max_retries
        print("✓ 504 raised after all retries exhausted")
    
    @pytest.mark.asyncio
    async def test_handles_api_error_response(self, mock_http_client, mock_model_cache, mock_auth_manager):
        """
        What it does: Handles API error response.
        Goal: Verify error response handling.
        """
        from fastapi import HTTPException
        
        print("Setup: Mock make_request that returns error...")
        
        mock_response = AsyncMock()
        mock_response.status_code = 500
        # Use simple error text without curly braces to avoid loguru format issues
        mock_response.aread = AsyncMock(return_value=b'Internal server error')
        mock_response.aclose = AsyncMock()
        
        async def mock_make_request():
            return mock_response
        
        print("Action: Running stream_with_first_token_retry with error response...")
        
        with pytest.raises(HTTPException) as exc_info:
            async for chunk in stream_with_first_token_retry(
                mock_make_request,
                mock_http_client,
                "claude-sonnet-4",
                mock_model_cache,
                mock_auth_manager,
                max_retries=3,
                first_token_timeout=15
            ):
                pass
        
        print(f"Caught HTTPException: {exc_info.value.status_code}")
        assert exc_info.value.status_code == 500
        print("✓ API error response handled")
    
    @pytest.mark.asyncio
    async def test_propagates_non_timeout_errors(self, mock_http_client, mock_model_cache, mock_auth_manager):
        """
        What it does: Propagates non-timeout errors without retry.
        Goal: Verify only timeout errors trigger retry.
        """
        print("Setup: Mock make_request that raises RuntimeError...")
        
        mock_response = AsyncMock()
        mock_response.status_code = 200
        mock_response.aclose = AsyncMock()
        
        call_count = 0
        
        async def mock_make_request():
            nonlocal call_count
            call_count += 1
            return mock_response
        
        async def mock_parse_kiro_stream_error(*args, **kwargs):
            raise RuntimeError("Test error")
            yield  # Make it a generator
        
        print("Action: Running stream_with_first_token_retry with RuntimeError...")
        
        with patch('kiro.streaming_openai.parse_kiro_stream', mock_parse_kiro_stream_error):
            with pytest.raises(RuntimeError) as exc_info:
                async for chunk in stream_with_first_token_retry(
                    mock_make_request,
                    mock_http_client,
                    "claude-sonnet-4",
                    mock_model_cache,
                    mock_auth_manager,
                    max_retries=3,
                    first_token_timeout=15
                ):
                    pass
        
        print(f"Caught RuntimeError: {exc_info.value}")
        print(f"make_request was called {call_count} times")
        
        # Should only be called once - no retry for non-timeout errors
        assert call_count == 1
        assert "Test error" in str(exc_info.value)
        print("✓ Non-timeout errors propagated without retry")
    
    @pytest.mark.asyncio
    async def test_closes_response_on_retry(self, mock_http_client, mock_model_cache, mock_auth_manager):
        """
        What it does: Closes response when retrying.
        Goal: Verify resource cleanup on retry.
        """
        print("Setup: Mock responses for retry...")
        
        mock_response1 = AsyncMock()
        mock_response1.status_code = 200
        mock_response1.aclose = AsyncMock()
        
        mock_response2 = AsyncMock()
        mock_response2.status_code = 200
        mock_response2.aclose = AsyncMock()
        
        responses = [mock_response1, mock_response2]
        call_count = 0
        
        async def mock_make_request():
            nonlocal call_count
            response = responses[call_count]
            call_count += 1
            return response
        
        # First call raises timeout, second succeeds
        timeout_raised = False
        
        async def mock_parse_kiro_stream_with_retry(*args, **kwargs):
            nonlocal timeout_raised
            if not timeout_raised:
                timeout_raised = True
                raise FirstTokenTimeoutError("Timeout!")
            yield KiroEvent(type="content", content="Success")
        
        print("Action: Running stream_with_first_token_retry...")
        
        with patch('kiro.streaming_openai.parse_kiro_stream', mock_parse_kiro_stream_with_retry):
            with patch('kiro.streaming_openai.parse_bracket_tool_calls', return_value=[]):
                async for chunk in stream_with_first_token_retry(
                    mock_make_request,
                    mock_http_client,
                    "claude-sonnet-4",
                    mock_model_cache,
                    mock_auth_manager,
                    max_retries=3,
                    first_token_timeout=15
                ):
                    pass
        
        print("Check: First response should be closed...")
        mock_response1.aclose.assert_called()
        print("✓ Response closed on retry")


# ==================================================================================================
# Tests for collect_stream_response()
# ==================================================================================================

class TestCollectStreamResponse:
    """Tests for collect_stream_response() function."""
    
    @pytest.mark.asyncio
    async def test_collects_content(self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager):
        """
        What it does: Collects content from stream.
        Goal: Verify content accumulation.
        """
        print("Setup: Mock stream with content...")
        
        async def mock_parse_kiro_stream(*args, **kwargs):
            yield KiroEvent(type="content", content="Hello")
            yield KiroEvent(type="content", content=" World")
        
        print("Action: Collecting stream response...")
        
        with patch('kiro.streaming_openai.parse_kiro_stream', mock_parse_kiro_stream):
            with patch('kiro.streaming_openai.parse_bracket_tool_calls', return_value=[]):
                result = await collect_stream_response(
                    mock_http_client, mock_response, "claude-sonnet-4",
                    mock_model_cache, mock_auth_manager
                )
        
        print(f"Result: {result}")
        
        assert result["choices"][0]["message"]["content"] == "Hello World"
        print("✓ Content collected correctly")
    
    @pytest.mark.asyncio
    async def test_collects_reasoning_content(self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager):
        """
        What it does: Collects reasoning content from stream.
        Goal: Verify reasoning content accumulation.
        """
        print("Setup: Mock stream with thinking content...")
        
        async def mock_parse_kiro_stream(*args, **kwargs):
            yield KiroEvent(type="thinking", thinking_content="Let me think...")
            yield KiroEvent(type="content", content="Answer")
        
        print("Action: Collecting stream response with reasoning mode...")
        
        with patch('kiro.streaming_openai.parse_kiro_stream', mock_parse_kiro_stream):
            with patch('kiro.streaming_openai.parse_bracket_tool_calls', return_value=[]):
                with patch('kiro.streaming_openai.FAKE_REASONING_HANDLING', 'as_reasoning_content'):
                    result = await collect_stream_response(
                        mock_http_client, mock_response, "claude-sonnet-4",
                        mock_model_cache, mock_auth_manager
                    )
        
        print(f"Result: {result}")
        
        message = result["choices"][0]["message"]
        assert "reasoning_content" in message
        assert message["reasoning_content"] == "Let me think..."
        print("✓ Reasoning content collected correctly")
    
    @pytest.mark.asyncio
    async def test_collects_tool_calls(self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager):
        """
        What it does: Collects tool calls from stream.
        Goal: Verify tool call accumulation.
        """
        print("Setup: Mock stream with tool calls...")
        
        async def mock_parse_kiro_stream(*args, **kwargs):
            yield KiroEvent(type="tool_use", tool_use={
                "id": "call_1", "type": "function",
                "function": {"name": "func1", "arguments": '{"a": 1}'}
            })
        
        print("Action: Collecting stream response...")
        
        with patch('kiro.streaming_openai.parse_kiro_stream', mock_parse_kiro_stream):
            with patch('kiro.streaming_openai.parse_bracket_tool_calls', return_value=[]):
                result = await collect_stream_response(
                    mock_http_client, mock_response, "claude-sonnet-4",
                    mock_model_cache, mock_auth_manager
                )
        
        print(f"Result: {result}")
        
        message = result["choices"][0]["message"]
        assert "tool_calls" in message
        assert len(message["tool_calls"]) == 1
        assert message["tool_calls"][0]["function"]["name"] == "func1"
        print("✓ Tool calls collected correctly")
    
    @pytest.mark.asyncio
    async def test_tool_calls_have_no_index(self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager):
        """
        What it does: Collected tool calls don't have index field.
        Goal: Verify index is removed for non-streaming.
        """
        print("Setup: Mock stream with tool calls...")
        
        async def mock_parse_kiro_stream(*args, **kwargs):
            yield KiroEvent(type="tool_use", tool_use={
                "id": "call_1", "type": "function",
                "function": {"name": "func1", "arguments": "{}"}
            })
        
        print("Action: Collecting stream response...")
        
        with patch('kiro.streaming_openai.parse_kiro_stream', mock_parse_kiro_stream):
            with patch('kiro.streaming_openai.parse_bracket_tool_calls', return_value=[]):
                result = await collect_stream_response(
                    mock_http_client, mock_response, "claude-sonnet-4",
                    mock_model_cache, mock_auth_manager
                )
        
        print(f"Result: {result}")
        
        message = result["choices"][0]["message"]
        for tc in message.get("tool_calls", []):
            assert "index" not in tc
        
        print("✓ Tool calls have no index field")
    
    @pytest.mark.asyncio
    async def test_includes_usage(self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager):
        """
        What it does: Includes usage in response.
        Goal: Verify usage is included.
        """
        print("Setup: Mock stream with content...")
        
        async def mock_parse_kiro_stream(*args, **kwargs):
            yield KiroEvent(type="content", content="Hello")
            yield KiroEvent(type="context_usage", context_usage_percentage=5.0)
        
        print("Action: Collecting stream response...")
        
        with patch('kiro.streaming_openai.parse_kiro_stream', mock_parse_kiro_stream):
            with patch('kiro.streaming_openai.parse_bracket_tool_calls', return_value=[]):
                result = await collect_stream_response(
                    mock_http_client, mock_response, "claude-sonnet-4",
                    mock_model_cache, mock_auth_manager
                )
        
        print(f"Result: {result}")
        
        assert "usage" in result
        assert "prompt_tokens" in result["usage"]
        assert "completion_tokens" in result["usage"]
        assert "total_tokens" in result["usage"]
        print("✓ Usage included in response")
    
    @pytest.mark.asyncio
    async def test_sets_finish_reason_tool_calls(self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager):
        """
        What it does: Sets finish_reason to tool_calls when tools present.
        Goal: Verify correct finish reason.
        """
        print("Setup: Mock stream with tool calls...")
        
        async def mock_parse_kiro_stream(*args, **kwargs):
            yield KiroEvent(type="tool_use", tool_use={
                "id": "call_1", "type": "function",
                "function": {"name": "func1", "arguments": "{}"}
            })
        
        print("Action: Collecting stream response...")
        
        with patch('kiro.streaming_openai.parse_kiro_stream', mock_parse_kiro_stream):
            with patch('kiro.streaming_openai.parse_bracket_tool_calls', return_value=[]):
                result = await collect_stream_response(
                    mock_http_client, mock_response, "claude-sonnet-4",
                    mock_model_cache, mock_auth_manager
                )
        
        print(f"Result: {result}")
        
        assert result["choices"][0]["finish_reason"] == "tool_calls"
        print("✓ finish_reason is tool_calls")
    
    @pytest.mark.asyncio
    async def test_sets_finish_reason_stop(self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager):
        """
        What it does: Sets finish_reason to stop without tools.
        Goal: Verify correct finish reason.
        """
        print("Setup: Mock stream without tool calls...")
        
        async def mock_parse_kiro_stream(*args, **kwargs):
            yield KiroEvent(type="content", content="Hello")
            yield KiroEvent(type="usage", usage={"inputTokenCount": 10, "outputTokenCount": 1})
        
        print("Action: Collecting stream response...")
        
        with patch('kiro.streaming_openai.parse_kiro_stream', mock_parse_kiro_stream):
            with patch('kiro.streaming_openai.parse_bracket_tool_calls', return_value=[]):
                result = await collect_stream_response(
                    mock_http_client, mock_response, "claude-sonnet-4",
                    mock_model_cache, mock_auth_manager
                )
        
        print(f"Result: {result}")
        
        assert result["choices"][0]["finish_reason"] == "stop"
        print("✓ finish_reason is stop")
    
    @pytest.mark.asyncio
    async def test_generates_completion_id(self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager):
        """
        What it does: Generates completion ID.
        Goal: Verify ID is present.
        """
        print("Setup: Mock stream...")
        
        async def mock_parse_kiro_stream(*args, **kwargs):
            yield KiroEvent(type="content", content="Hello")
        
        print("Action: Collecting stream response...")
        
        with patch('kiro.streaming_openai.parse_kiro_stream', mock_parse_kiro_stream):
            with patch('kiro.streaming_openai.parse_bracket_tool_calls', return_value=[]):
                result = await collect_stream_response(
                    mock_http_client, mock_response, "claude-sonnet-4",
                    mock_model_cache, mock_auth_manager
                )
        
        print(f"ID: {result['id']}")
        
        assert result["id"].startswith("chatcmpl-")
        print("✓ Completion ID generated")
    
    @pytest.mark.asyncio
    async def test_includes_model_name(self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager):
        """
        What it does: Includes model name in response.
        Goal: Verify model is included.
        """
        print("Setup: Mock stream...")
        
        async def mock_parse_kiro_stream(*args, **kwargs):
            yield KiroEvent(type="content", content="Hello")
        
        print("Action: Collecting stream response...")
        
        with patch('kiro.streaming_openai.parse_kiro_stream', mock_parse_kiro_stream):
            with patch('kiro.streaming_openai.parse_bracket_tool_calls', return_value=[]):
                result = await collect_stream_response(
                    mock_http_client, mock_response, "claude-sonnet-4",
                    mock_model_cache, mock_auth_manager
                )
        
        print(f"Model: {result['model']}")
        
        assert result["model"] == "claude-sonnet-4"
        print("✓ Model name included")
    
    @pytest.mark.asyncio
    async def test_object_is_chat_completion(self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager):
        """
        What it does: Sets object to chat.completion.
        Goal: Verify OpenAI format.
        """
        print("Setup: Mock stream...")
        
        async def mock_parse_kiro_stream(*args, **kwargs):
            yield KiroEvent(type="content", content="Hello")
        
        print("Action: Collecting stream response...")
        
        with patch('kiro.streaming_openai.parse_kiro_stream', mock_parse_kiro_stream):
            with patch('kiro.streaming_openai.parse_bracket_tool_calls', return_value=[]):
                result = await collect_stream_response(
                    mock_http_client, mock_response, "claude-sonnet-4",
                    mock_model_cache, mock_auth_manager
                )
        
        print(f"Object: {result['object']}")
        
        assert result["object"] == "chat.completion"
        print("✓ Object is chat.completion")


# ==================================================================================================
# Tests for error handling
# ==================================================================================================

class TestStreamingOpenaiErrorHandling:
    """Tests for error handling in streaming_openai."""
    
    @pytest.mark.asyncio
    async def test_propagates_first_token_timeout_error(self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager):
        """
        What it does: Propagates FirstTokenTimeoutError.
        Goal: Verify timeout error is propagated for retry.
        """
        print("Setup: Mock stream that raises timeout...")
        
        async def mock_parse_kiro_stream(*args, **kwargs):
            raise FirstTokenTimeoutError("Timeout!")
            yield  # Make it a generator
        
        print("Action: Streaming to OpenAI format with timeout...")
        
        with patch('kiro.streaming_openai.parse_kiro_stream', mock_parse_kiro_stream):
            with pytest.raises(FirstTokenTimeoutError):
                async for chunk in stream_kiro_to_openai(
                    mock_http_client, mock_response, "claude-sonnet-4",
                    mock_model_cache, mock_auth_manager
                ):
                    pass
        
        print("✓ FirstTokenTimeoutError propagated correctly")
    
    @pytest.mark.asyncio
    async def test_handles_generator_exit_gracefully(self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager):
        """
        What it does: Handles GeneratorExit gracefully without re-raising.
        Goal: Verify client disconnect is handled without error.
        """
        print("Setup: Mock stream that raises GeneratorExit...")
        
        async def mock_parse_kiro_stream(*args, **kwargs):
            yield KiroEvent(type="content", content="Hello")
            raise GeneratorExit()
        
        print("Action: Streaming to OpenAI format with GeneratorExit...")
        chunks = []
        
        with patch('kiro.streaming_openai.parse_kiro_stream', mock_parse_kiro_stream):
            with patch('kiro.streaming_openai.parse_bracket_tool_calls', return_value=[]):
                # GeneratorExit is caught internally and not re-raised
                # This is correct behavior - client disconnect should be handled gracefully
                async for chunk in stream_kiro_to_openai(
                    mock_http_client, mock_response, "claude-sonnet-4",
                    mock_model_cache, mock_auth_manager
                ):
                    chunks.append(chunk)
        
        print(f"Received {len(chunks)} chunks before disconnect")
        # Response should be closed
        mock_response.aclose.assert_called()
        print("✓ GeneratorExit handled gracefully")
    
    @pytest.mark.asyncio
    async def test_propagates_other_exceptions(self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager):
        """
        What it does: Propagates other exceptions.
        Goal: Verify errors are not swallowed.
        """
        print("Setup: Mock stream that raises RuntimeError...")
        
        async def mock_parse_kiro_stream(*args, **kwargs):
            yield KiroEvent(type="content", content="Hello")
            raise RuntimeError("Test error")
        
        print("Action: Streaming to OpenAI format with RuntimeError...")
        
        with patch('kiro.streaming_openai.parse_kiro_stream', mock_parse_kiro_stream):
            with patch('kiro.streaming_openai.parse_bracket_tool_calls', return_value=[]):
                with pytest.raises(RuntimeError) as exc_info:
                    async for chunk in stream_kiro_to_openai(
                        mock_http_client, mock_response, "claude-sonnet-4",
                        mock_model_cache, mock_auth_manager
                    ):
                        pass
        
        print(f"Caught exception: {exc_info.value}")
        assert "Test error" in str(exc_info.value)
        print("✓ RuntimeError propagated correctly")
    
    @pytest.mark.asyncio
    async def test_aclose_error_does_not_mask_original(self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager):
        """
        What it does: aclose() error doesn't mask original error.
        Goal: Verify original exception is propagated.
        """
        print("Setup: Mock response with error in aclose()...")
        
        mock_response.aclose = AsyncMock(side_effect=ConnectionError("Connection lost"))
        
        async def mock_parse_kiro_stream(*args, **kwargs):
            yield KiroEvent(type="content", content="Hello")
            raise RuntimeError("Original error")
        
        print("Action: Streaming to OpenAI format with error and aclose error...")
        
        with patch('kiro.streaming_openai.parse_kiro_stream', mock_parse_kiro_stream):
            with patch('kiro.streaming_openai.parse_bracket_tool_calls', return_value=[]):
                with pytest.raises(RuntimeError) as exc_info:
                    async for chunk in stream_kiro_to_openai(
                        mock_http_client, mock_response, "claude-sonnet-4",
                        mock_model_cache, mock_auth_manager
                    ):
                        pass
        
        print(f"Caught exception: {exc_info.value}")
        assert "Original error" in str(exc_info.value)
        print("✓ Original error not masked by aclose error")


# ==================================================================================================
# Tests for bracket tool calls
# ==================================================================================================

class TestStreamingOpenaiBracketToolCalls:
    """Tests for bracket-style tool call handling."""
    
    @pytest.mark.asyncio
    async def test_detects_bracket_tool_calls(self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager):
        """
        What it does: Detects bracket-style tool calls in content.
        Goal: Verify bracket tool call detection.
        """
        print("Setup: Mock stream with bracket tool calls...")
        
        async def mock_parse_kiro_stream(*args, **kwargs):
            yield KiroEvent(type="content", content="[tool_call: func1]")
        
        bracket_tool_calls = [
            {"id": "call_1", "type": "function", "function": {"name": "func1", "arguments": "{}"}}
        ]
        
        print("Action: Streaming to OpenAI format...")
        chunks = []
        
        with patch('kiro.streaming_openai.parse_kiro_stream', mock_parse_kiro_stream):
            with patch('kiro.streaming_openai.parse_bracket_tool_calls', return_value=bracket_tool_calls):
                async for chunk in stream_kiro_to_openai(
                    mock_http_client, mock_response, "claude-sonnet-4",
                    mock_model_cache, mock_auth_manager
                ):
                    chunks.append(chunk)
        
        print(f"Received {len(chunks)} chunks")
        
        # Should have tool_calls chunk
        tool_chunks = [c for c in chunks if '"tool_calls"' in c]
        assert len(tool_chunks) >= 1
        print("✓ Bracket tool calls detected")
    
    @pytest.mark.asyncio
    async def test_deduplicates_tool_calls(self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager):
        """
        What it does: Deduplicates tool calls from stream and bracket.
        Goal: Verify deduplication.
        """
        print("Setup: Mock stream with duplicate tool calls...")
        
        async def mock_parse_kiro_stream(*args, **kwargs):
            yield KiroEvent(type="content", content="text")
            yield KiroEvent(type="tool_use", tool_use={
                "id": "call_1", "type": "function",
                "function": {"name": "func1", "arguments": "{}"}
            })
        
        # Same tool call from bracket detection
        bracket_tool_calls = [
            {"id": "call_1", "type": "function", "function": {"name": "func1", "arguments": "{}"}}
        ]
        
        print("Action: Streaming to OpenAI format...")
        chunks = []
        
        with patch('kiro.streaming_openai.parse_kiro_stream', mock_parse_kiro_stream):
            with patch('kiro.streaming_openai.parse_bracket_tool_calls', return_value=bracket_tool_calls):
                with patch('kiro.streaming_openai.deduplicate_tool_calls') as mock_dedup:
                    mock_dedup.return_value = [
                        {"id": "call_1", "type": "function", "function": {"name": "func1", "arguments": "{}"}}
                    ]
                    async for chunk in stream_kiro_to_openai(
                        mock_http_client, mock_response, "claude-sonnet-4",
                        mock_model_cache, mock_auth_manager
                    ):
                        chunks.append(chunk)
                    
                    # Verify deduplicate was called
                    mock_dedup.assert_called()
        
        print("✓ Tool calls deduplicated")


# ==================================================================================================
# Tests for metering data
# ==================================================================================================

class TestStreamingOpenaiMeteringData:
    """Tests for metering data handling."""
    
    @pytest.mark.asyncio
    async def test_includes_credits_used_in_usage(self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager):
        """
        What it does: Includes credits_used in usage when metering data present.
        Goal: Verify metering data is included.
        """
        print("Setup: Mock stream with metering data...")
        
        async def mock_parse_kiro_stream(*args, **kwargs):
            yield KiroEvent(type="content", content="Hello")
            yield KiroEvent(type="usage", usage={"credits": 0.001})
        
        print("Action: Streaming to OpenAI format...")
        chunks = []
        
        with patch('kiro.streaming_openai.parse_kiro_stream', mock_parse_kiro_stream):
            with patch('kiro.streaming_openai.parse_bracket_tool_calls', return_value=[]):
                async for chunk in stream_kiro_to_openai(
                    mock_http_client, mock_response, "claude-sonnet-4",
                    mock_model_cache, mock_auth_manager
                ):
                    chunks.append(chunk)
        
        print(f"Received {len(chunks)} chunks")
        
        # Final chunk should have credits_used
        final_chunk = chunks[-2]  # Before [DONE]
        assert '"credits_used"' in final_chunk
        print("✓ credits_used included in usage")


# ==================================================================================================
# Tests for truncation detection
# ==================================================================================================

class TestStreamingOpenaiTruncationDetection:
    """Tests for truncation detection in OpenAI streaming."""
    
    @pytest.mark.asyncio
    async def test_finish_reason_is_length_when_truncated(self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager):
        """
        What it does: Sets finish_reason to length when content is truncated.
        Goal: Verify truncation detection without completion signals.
        """
        print("Setup: Mock stream without completion signals (truncated)...")
        
        async def mock_parse_kiro_stream(*args, **kwargs):
            yield KiroEvent(type="content", content="This response was cut off mid-sentence because")
            # No usage event = truncation
        
        print("Action: Streaming to OpenAI format...")
        chunks = []
        
        with patch('kiro.streaming_openai.parse_kiro_stream', mock_parse_kiro_stream):
            with patch('kiro.streaming_openai.parse_bracket_tool_calls', return_value=[]):
                async for chunk in stream_kiro_to_openai(
                    mock_http_client, mock_response, "claude-sonnet-4",
                    mock_model_cache, mock_auth_manager
                ):
                    chunks.append(chunk)
        
        print(f"Received {len(chunks)} chunks")
        
        # Final chunk before [DONE] should have finish_reason: length
        final_chunk = chunks[-2]  # Before [DONE]
        print(f"Comparing finish_reason: Expected 'length', Got chunk: {final_chunk}")
        assert '"finish_reason": "length"' in final_chunk
        print("✓ finish_reason is length when truncated")
    
    @pytest.mark.asyncio
    async def test_finish_reason_is_tool_calls_even_without_completion_signals(self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager):
        """
        What it does: Sets finish_reason to tool_calls when tool calls present.
        Goal: Verify tool_calls take priority (not confused with content truncation).
        """
        print("Setup: Mock stream with tool calls but no completion signals...")
        
        async def mock_parse_kiro_stream(*args, **kwargs):
            yield KiroEvent(type="content", content="Let me call a tool")
            yield KiroEvent(type="tool_use", tool_use={
                "id": "call_1", "type": "function",
                "function": {"name": "get_weather", "arguments": "{}"}
            })
            # No usage event, but tool calls present = tool_calls finish_reason
        
        print("Action: Streaming to OpenAI format...")
        chunks = []
        
        with patch('kiro.streaming_openai.parse_kiro_stream', mock_parse_kiro_stream):
            with patch('kiro.streaming_openai.parse_bracket_tool_calls', return_value=[]):
                async for chunk in stream_kiro_to_openai(
                    mock_http_client, mock_response, "claude-sonnet-4",
                    mock_model_cache, mock_auth_manager
                ):
                    chunks.append(chunk)
        
        print(f"Received {len(chunks)} chunks")
        
        # Tool calls take priority (not confused with content truncation)
        final_chunk = chunks[-2]  # Before [DONE]
        print(f"Comparing finish_reason: Expected 'tool_calls', Got chunk: {final_chunk}")
        assert '"finish_reason": "tool_calls"' in final_chunk
        print("✓ finish_reason is tool_calls (not confused with content truncation)")
    
    @pytest.mark.asyncio
    async def test_finish_reason_is_stop_with_completion_signals(self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager):
        """
        What it does: Sets finish_reason to stop when completion signals present.
        Goal: Verify normal completion is detected correctly.
        """
        print("Setup: Mock stream with completion signals (not truncated)...")
        
        async def mock_parse_kiro_stream(*args, **kwargs):
            yield KiroEvent(type="content", content="Complete response")
            yield KiroEvent(type="usage", usage={"inputTokenCount": 10, "outputTokenCount": 5})
        
        print("Action: Streaming to OpenAI format...")
        chunks = []
        
        with patch('kiro.streaming_openai.parse_kiro_stream', mock_parse_kiro_stream):
            with patch('kiro.streaming_openai.parse_bracket_tool_calls', return_value=[]):
                async for chunk in stream_kiro_to_openai(
                    mock_http_client, mock_response, "claude-sonnet-4",
                    mock_model_cache, mock_auth_manager
                ):
                    chunks.append(chunk)
        
        print(f"Received {len(chunks)} chunks")
        
        # With completion signals, should be stop
        final_chunk = chunks[-2]  # Before [DONE]
        print(f"Comparing finish_reason: Expected 'stop', Got chunk: {final_chunk}")
        assert '"finish_reason": "stop"' in final_chunk
        print("✓ finish_reason is stop with completion signals")
    
    @pytest.mark.asyncio
    async def test_collect_extracts_finish_reason_from_chunks(self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager):
        """
        What it does: Non-streaming extracts finish_reason from streaming chunks.
        Goal: Verify collect_stream_response correctly extracts finish_reason.
        """
        print("Setup: Mock stream without completion signals...")
        
        async def mock_parse_kiro_stream(*args, **kwargs):
            yield KiroEvent(type="content", content="Truncated")
            # No usage = truncation
        
        print("Action: Collecting stream response...")
        
        with patch('kiro.streaming_openai.parse_kiro_stream', mock_parse_kiro_stream):
            with patch('kiro.streaming_openai.parse_bracket_tool_calls', return_value=[]):
                result = await collect_stream_response(
                    mock_http_client, mock_response, "claude-sonnet-4",
                    mock_model_cache, mock_auth_manager
                )
        
        print(f"Result finish_reason: {result['choices'][0]['finish_reason']}")
        
        # Should extract "length" from streaming chunks
        assert result["choices"][0]["finish_reason"] == "length"
        print("✓ collect_stream_response extracts finish_reason correctly")

# ==================================================================================================
# Native reasoning and refusals
# ==================================================================================================

def _parse_openai_chunks(chunks):
    """Parses SSE chunks into the list of JSON objects they carry (without [DONE])."""
    parsed = []
    for chunk in chunks:
        payload = chunk[len("data: "):].strip()
        if payload and payload != "[DONE]":
            parsed.append(json.loads(payload))
    return parsed


async def _run_openai_stream(events, mock_http_client, mock_response, mock_model_cache, mock_auth_manager,
                             handling="as_reasoning_content"):
    """Runs the OpenAI streaming formatter over the given KiroEvents and returns its chunks."""
    async def mock_parse_kiro_stream(*args, **kwargs):
        for event in events:
            yield event
    
    chunks = []
    with patch('kiro.streaming_openai.parse_kiro_stream', mock_parse_kiro_stream):
        with patch('kiro.streaming_openai.FAKE_REASONING_HANDLING', handling):
            async for chunk in stream_kiro_to_openai(
                mock_http_client, mock_response, "claude-opus-5", mock_model_cache, mock_auth_manager
            ):
                chunks.append(chunk)
    return chunks


REFUSAL = {
    "category": "REASONING_EXTRACTION",
    "explanation": "The selected model cannot continue this conversation.",
}


class TestStreamingOpenaiNativeReasoning:
    """Tests for the model's own reasoning in OpenAI streaming."""
    
    @pytest.mark.asyncio
    @pytest.mark.parametrize("handling", ["as_reasoning_content", "remove", "pass", "strip_tags"])
    async def test_native_reasoning_always_goes_to_reasoning_content(
        self, handling, mock_http_client, mock_response, mock_model_cache, mock_auth_manager
    ):
        """
        What it does: Verifies native reasoning is sent as reasoning_content in every handling mode.
        Goal: FAKE_REASONING_HANDLING governs fake reasoning only; the model's own reasoning
              must not be turned into answer text by it.
        """
        events = [
            KiroEvent(type="thinking", thinking_content="Counting multiples", thinking_is_native=True),
            KiroEvent(type="content", content="381"),
            KiroEvent(type="context_usage", context_usage_percentage=1.0),
        ]
        
        chunks = _parse_openai_chunks(await _run_openai_stream(
            events, mock_http_client, mock_response, mock_model_cache, mock_auth_manager, handling
        ))
        
        deltas = [c["choices"][0]["delta"] for c in chunks]
        print(f"[{handling}] deltas: {deltas}")
        assert {"role": "assistant", "reasoning_content": "Counting multiples"} in deltas
        assert all("Counting multiples" not in (d.get("content") or "") for d in deltas)
    
    @pytest.mark.asyncio
    async def test_fake_reasoning_still_follows_handling_mode(
        self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager
    ):
        """
        What it does: Verifies reasoning extracted from tags still becomes content in "pass" mode.
        Goal: The existing behaviour of fake reasoning must not change.
        """
        events = [
            KiroEvent(type="thinking", thinking_content="<thinking>fake</thinking>"),
            KiroEvent(type="content", content="answer"),
        ]
        
        chunks = _parse_openai_chunks(await _run_openai_stream(
            events, mock_http_client, mock_response, mock_model_cache, mock_auth_manager, "pass"
        ))
        
        deltas = [c["choices"][0]["delta"] for c in chunks]
        assert deltas[0] == {"role": "assistant", "content": "<thinking>fake</thinking>"}
        assert all("reasoning_content" not in d for d in deltas)
    
    @pytest.mark.asyncio
    async def test_signature_event_produces_no_chunk(
        self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager
    ):
        """
        What it does: Verifies a reasoning signature produces nothing in the OpenAI format.
        Goal: OpenAI has no field for it; it must neither leak into text nor break the stream.
        """
        events = [
            KiroEvent(type="thinking", thinking_content="thought", thinking_is_native=True),
            KiroEvent(type="thinking_signature", thinking_signature="SIG=="),
            KiroEvent(type="content", content="answer"),
        ]
        
        raw = await _run_openai_stream(events, mock_http_client, mock_response, mock_model_cache, mock_auth_manager)
        
        assert all("SIG==" not in chunk for chunk in raw)
        assert raw[-1] == "data: [DONE]\n\n"
    
    @pytest.mark.asyncio
    async def test_reasoning_only_response_finishes_normally(
        self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager
    ):
        """
        What it does: Verifies a response with reasoning and a tool call but no text is well formed.
        Goal: This is the common shape of an agent turn on a thinking model.
        """
        events = [
            KiroEvent(type="thinking", thinking_content="I should read the file", thinking_is_native=True),
            KiroEvent(type="stop", stop_reason="TOOL_USE"),
            KiroEvent(type="tool_use", tool_use={
                "id": "t1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a"}'}
            }),
        ]
        
        chunks = _parse_openai_chunks(await _run_openai_stream(
            events, mock_http_client, mock_response, mock_model_cache, mock_auth_manager
        ))
        
        assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"
        assert any("tool_calls" in c["choices"][0]["delta"] for c in chunks)
        assert chunks[0]["choices"][0]["delta"]["reasoning_content"] == "I should read the file"
    
    @pytest.mark.asyncio
    async def test_reasoning_counts_towards_completion_tokens(
        self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager
    ):
        """
        What it does: Verifies reasoning text is included in completion_tokens.
        Goal: Reasoning is output the user pays for; usage must reflect it.
        """
        with_reasoning = _parse_openai_chunks(await _run_openai_stream(
            [KiroEvent(type="thinking", thinking_content="a long chain of reasoning " * 20, thinking_is_native=True),
             KiroEvent(type="content", content="ok")],
            mock_http_client, mock_response, mock_model_cache, mock_auth_manager
        ))
        without = _parse_openai_chunks(await _run_openai_stream(
            [KiroEvent(type="content", content="ok")],
            mock_http_client, mock_response, mock_model_cache, mock_auth_manager
        ))
        
        assert with_reasoning[-1]["usage"]["completion_tokens"] > without[-1]["usage"]["completion_tokens"]


class TestStreamingOpenaiRefusal:
    """Tests for a request Kiro declined, in OpenAI streaming."""
    
    @pytest.mark.asyncio
    async def test_refusal_sets_content_filter_and_refusal_text(
        self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager
    ):
        """
        What it does: Verifies a refusal yields finish_reason "content_filter" and a refusal field.
        Goal: This used to be an empty answer with finish_reason "stop" - indistinguishable
              from the model simply saying nothing.
        """
        events = [
            KiroEvent(type="stop", stop_reason="CONTENT_FILTERED", refusal=REFUSAL),
            KiroEvent(type="context_usage", context_usage_percentage=0.7),
        ]
        
        raw = await _run_openai_stream(events, mock_http_client, mock_response, mock_model_cache, mock_auth_manager)
        chunks = _parse_openai_chunks(raw)
        
        print(f"Chunks: {chunks}")
        assert len(chunks) == 2
        assert chunks[0]["choices"][0]["delta"] == {
            "refusal": "The selected model cannot continue this conversation. "
                       "(Kiro refusal category: REASONING_EXTRACTION)",
            "role": "assistant",
        }
        assert chunks[0]["choices"][0]["finish_reason"] is None
        assert chunks[1]["choices"][0]["finish_reason"] == "content_filter"
        assert chunks[1]["choices"][0]["delta"] == {}
        assert "usage" in chunks[1]
        assert raw[-1] == "data: [DONE]\n\n"
    
    @pytest.mark.asyncio
    async def test_refusal_never_appears_as_answer_text(
        self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager
    ):
        """
        What it does: Verifies the explanation is not sent as content.
        Goal: Content is replayed to the model on the next turn; Kiro's explanation is not
              something the assistant said.
        """
        events = [KiroEvent(type="stop", stop_reason="CONTENT_FILTERED", refusal=REFUSAL)]
        
        chunks = _parse_openai_chunks(await _run_openai_stream(
            events, mock_http_client, mock_response, mock_model_cache, mock_auth_manager
        ))
        
        assert all("content" not in c["choices"][0]["delta"] for c in chunks)
    
    @pytest.mark.asyncio
    async def test_refusal_after_partial_content_keeps_single_role(
        self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager
    ):
        """
        What it does: Verifies a refusal that follows some text does not repeat the role.
        Goal: The role belongs to the first chunk only.
        """
        events = [
            KiroEvent(type="content", content="I started to "),
            KiroEvent(type="stop", stop_reason="CONTENT_FILTERED", refusal=REFUSAL),
            KiroEvent(type="context_usage", context_usage_percentage=0.7),
        ]
        
        chunks = _parse_openai_chunks(await _run_openai_stream(
            events, mock_http_client, mock_response, mock_model_cache, mock_auth_manager
        ))
        
        deltas = [c["choices"][0]["delta"] for c in chunks]
        print(f"Deltas: {deltas}")
        assert sum(1 for d in deltas if "role" in d) == 1
        assert deltas[0] == {"role": "assistant", "content": "I started to "}
        assert "refusal" in deltas[1] and "role" not in deltas[1]
        assert chunks[-1]["choices"][0]["finish_reason"] == "content_filter"
    
    @pytest.mark.asyncio
    async def test_refusal_wins_over_truncation_and_tool_calls(
        self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager
    ):
        """
        What it does: Verifies a refusal decides the finish reason even with text and no
                      completion signal, and even with a tool call present.
        Goal: Of everything that can be true at once, the refusal is what the user must learn.
        """
        events = [
            KiroEvent(type="content", content="partial"),
            KiroEvent(type="stop", stop_reason="CONTENT_FILTERED", refusal=REFUSAL),
            KiroEvent(type="tool_use", tool_use={
                "id": "t1", "type": "function", "function": {"name": "f", "arguments": "{}"}
            }),
        ]
        
        chunks = _parse_openai_chunks(await _run_openai_stream(
            events, mock_http_client, mock_response, mock_model_cache, mock_auth_manager
        ))
        
        assert chunks[-1]["choices"][0]["finish_reason"] == "content_filter"
    
    @pytest.mark.asyncio
    @pytest.mark.parametrize("refusal, expected_fragment", [
        ({"category": "", "explanation": ""}, "The model declined"),
        ({"category": "CYBER", "explanation": ""}, "CYBER"),
        ({}, "The model declined"),
    ])
    async def test_refusal_without_details_still_has_text(
        self, refusal, expected_fragment, mock_http_client, mock_response, mock_model_cache, mock_auth_manager
    ):
        """
        What it does: Verifies an unexplained refusal still produces readable text.
        Goal: The refusal field must never be empty.
        """
        events = [KiroEvent(type="stop", stop_reason="CONTENT_FILTERED", refusal=refusal)]
        
        chunks = _parse_openai_chunks(await _run_openai_stream(
            events, mock_http_client, mock_response, mock_model_cache, mock_auth_manager
        ))
        
        assert expected_fragment in chunks[0]["choices"][0]["delta"]["refusal"]
    
    @pytest.mark.asyncio
    @pytest.mark.parametrize("stop_reason, expected", [("END_TURN", "stop"), ("SOMETHING_NEW", "stop"), (None, "stop")])
    async def test_stop_without_refusal_does_not_change_finish_reason(
        self, stop_reason, expected, mock_http_client, mock_response, mock_model_cache, mock_auth_manager
    ):
        """
        What it does: Verifies an ordinary or unknown stop reason leaves finish_reason as before.
        Goal: Only a refusal changes the outcome; Kiro adding a stop reason must break nothing.
        """
        events = [
            KiroEvent(type="content", content="hello"),
            KiroEvent(type="stop", stop_reason=stop_reason),
            KiroEvent(type="context_usage", context_usage_percentage=1.0),
        ]
        
        chunks = _parse_openai_chunks(await _run_openai_stream(
            events, mock_http_client, mock_response, mock_model_cache, mock_auth_manager
        ))
        
        assert chunks[-1]["choices"][0]["finish_reason"] == expected
        assert all("refusal" not in c["choices"][0]["delta"] for c in chunks)


class TestCollectStreamResponseNativeReasoningAndRefusal:
    """Tests for non-streaming OpenAI responses with native reasoning and refusals."""
    
    @pytest.mark.asyncio
    async def test_collects_native_reasoning(self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager):
        """
        What it does: Verifies native reasoning lands in message.reasoning_content.
        Goal: Streaming and non-streaming must offer the same thing.
        """
        async def mock_parse_kiro_stream(*args, **kwargs):
            yield KiroEvent(type="thinking", thinking_content="step 1, ", thinking_is_native=True)
            yield KiroEvent(type="thinking", thinking_content="step 2", thinking_is_native=True)
            yield KiroEvent(type="content", content="381")
        
        with patch('kiro.streaming_openai.parse_kiro_stream', mock_parse_kiro_stream):
            with patch('kiro.streaming_openai.FAKE_REASONING_HANDLING', 'remove'):
                result = await collect_stream_response(
                    mock_http_client, mock_response, "claude-opus-5", mock_model_cache, mock_auth_manager
                )
        
        message = result["choices"][0]["message"]
        print(f"Message: {message}")
        assert message["reasoning_content"] == "step 1, step 2"
        assert message["content"] == "381"
        assert "refusal" not in message
    
    @pytest.mark.asyncio
    async def test_collects_refusal(self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager):
        """
        What it does: Verifies a refusal lands in message.refusal with finish_reason "content_filter".
        Goal: A non-streaming client must be told about a declined request as well.
        """
        async def mock_parse_kiro_stream(*args, **kwargs):
            yield KiroEvent(type="stop", stop_reason="CONTENT_FILTERED", refusal=REFUSAL)
        
        with patch('kiro.streaming_openai.parse_kiro_stream', mock_parse_kiro_stream):
            result = await collect_stream_response(
                mock_http_client, mock_response, "claude-opus-5", mock_model_cache, mock_auth_manager
            )
        
        choice = result["choices"][0]
        print(f"Choice: {choice}")
        assert choice["finish_reason"] == "content_filter"
        assert choice["message"]["content"] == ""
        assert "REASONING_EXTRACTION" in choice["message"]["refusal"]
        assert choice["message"]["refusal"].startswith("The selected model cannot continue")
    
    @pytest.mark.asyncio
    async def test_normal_response_has_no_refusal_field(
        self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager
    ):
        """
        What it does: Verifies an ordinary response has no refusal field.
        Goal: The field must appear only when there is a refusal.
        """
        async def mock_parse_kiro_stream(*args, **kwargs):
            yield KiroEvent(type="content", content="hello")
            yield KiroEvent(type="stop", stop_reason="END_TURN")
            yield KiroEvent(type="context_usage", context_usage_percentage=1.0)
        
        with patch('kiro.streaming_openai.parse_kiro_stream', mock_parse_kiro_stream):
            result = await collect_stream_response(
                mock_http_client, mock_response, "claude-opus-5", mock_model_cache, mock_auth_manager
            )
        
        assert "refusal" not in result["choices"][0]["message"]
        assert result["choices"][0]["finish_reason"] == "stop"


class TestStreamingOpenaiFromRealFrames:
    """Tests that run real framed bytes through the whole OpenAI formatter, parser included."""
    
    @staticmethod
    def _response(chunks):
        response = AsyncMock()
        response.status_code = 200
        response.aclose = AsyncMock()
        
        async def aiter_bytes():
            for chunk in chunks:
                yield chunk
        
        response.aiter_bytes = aiter_bytes
        return response
    
    @pytest.mark.asyncio
    async def test_reasoning_answer_and_credits_from_frames(self, mock_http_client, mock_model_cache, mock_auth_manager):
        """
        What it does: Streams a framed response with reasoning, text, stop and metering.
        Goal: Verify nothing is lost between Kiro's bytes and the client's chunks, including
              credit usage, which the old parser never saw.
        """
        from conftest import (
            create_kiro_content_frame, create_kiro_context_usage_frame, create_kiro_metadata_frame,
            create_kiro_metering_frame, create_kiro_reasoning_frame, create_kiro_reasoning_signature_frame,
        )
        response = self._response([
            create_kiro_reasoning_frame("Multiples of 3: 333. "),
            create_kiro_reasoning_frame("Multiples of 7: 142.") + create_kiro_reasoning_signature_frame("SIG=="),
            create_kiro_content_frame("381 integers."),
            create_kiro_metadata_frame("END_TURN") + create_kiro_context_usage_frame(0.8)
            + create_kiro_metering_frame(0.0921),
        ])
        
        chunks = []
        with patch('kiro.streaming_core.FAKE_REASONING_ENABLED', False):
            async for chunk in stream_kiro_to_openai(
                mock_http_client, response, "claude-opus-5", mock_model_cache, mock_auth_manager
            ):
                chunks.append(chunk)
        
        parsed = _parse_openai_chunks(chunks)
        reasoning = "".join(c["choices"][0]["delta"].get("reasoning_content", "") for c in parsed)
        content = "".join(c["choices"][0]["delta"].get("content", "") for c in parsed)
        print(f"reasoning={reasoning!r} content={content!r} final={parsed[-1]}")
        assert reasoning == "Multiples of 3: 333. Multiples of 7: 142."
        assert content == "381 integers."
        assert parsed[-1]["choices"][0]["finish_reason"] == "stop"
        assert parsed[-1]["usage"]["credits_used"] == 0.0921
    
    @pytest.mark.asyncio
    async def test_real_kiro_refusal_bytes(self, mock_http_client, mock_model_cache, mock_auth_manager):
        """
        What it does: Streams the refusal response recorded from the real Kiro API.
        Goal: The exact bytes that used to produce a silent empty answer must now produce
              an explicit refusal.
        """
        from test_parsers import REAL_KIRO_REFUSAL_RESPONSE
        response = self._response([REAL_KIRO_REFUSAL_RESPONSE])
        
        chunks = []
        with patch('kiro.streaming_core.FAKE_REASONING_ENABLED', False):
            async for chunk in stream_kiro_to_openai(
                mock_http_client, response, "claude-opus-5", mock_model_cache, mock_auth_manager
            ):
                chunks.append(chunk)
        
        parsed = _parse_openai_chunks(chunks)
        print(f"Chunks: {parsed}")
        assert parsed[-1]["choices"][0]["finish_reason"] == "content_filter"
        assert "REASONING_EXTRACTION" in parsed[0]["choices"][0]["delta"]["refusal"]
        assert parsed[-1]["usage"]["completion_tokens"] == 0


# ==================================================================================================
# Reporting a failure inside the stream
# ==================================================================================================

from fastapi import HTTPException as _HTTPException

from kiro.streaming_core import KiroStreamError
from kiro.streaming_openai import format_stream_error_chunk


class TestFormatStreamErrorChunk:
    """Tests for format_stream_error_chunk()."""
    
    @staticmethod
    def _parse(chunk):
        assert chunk.startswith("data: ") and chunk.endswith("\n\n")
        return json.loads(chunk[len("data: "):])
    
    def test_kiro_stream_error(self):
        """
        What it does: Formats a failure Kiro reported inside the stream.
        Goal: The client must see Kiro's own words, not an answer that just stops.
        """
        chunk = format_stream_error_chunk(KiroStreamError("throttlingException", "Too many requests"))
        
        payload = self._parse(chunk)
        print(f"Payload: {payload}")
        assert payload == {"error": {
            "message": "Kiro reported an error while responding (throttlingException): Too many requests",
            "type": "kiro_api_error",
            "code": 500,
        }}
    
    def test_http_exception_uses_detail_and_status(self):
        """
        What it does: Formats an HTTPException, whose message lives in `detail`.
        Goal: The first-token timeout error is raised this way; its text and 504 must survive.
        """
        chunk = format_stream_error_chunk(_HTTPException(status_code=504, detail="Model did not respond within 15s"))
        
        payload = self._parse(chunk)
        assert payload["error"]["message"] == "Model did not respond within 15s"
        assert payload["error"]["code"] == 504
    
    def test_exception_without_message_uses_its_type(self):
        """
        What it does: Formats an exception that has no text.
        Goal: httpx.ReadTimeout often has an empty message; the client must still be told something.
        """
        import httpx
        
        payload = self._parse(format_stream_error_chunk(httpx.ReadTimeout("")))
        
        assert payload["error"]["message"] == "ReadTimeout"
    
    def test_non_ascii_message_is_kept_readable(self):
        """
        What it does: Formats a message with non-ASCII characters.
        Goal: The text must reach the client as written, not as escape sequences.
        """
        chunk = format_stream_error_chunk(ValueError("Ошибка — сбой"))
        
        assert "Ошибка — сбой" in chunk
    
    def test_message_with_quotes_and_newlines_stays_valid_json(self):
        """
        What it does: Formats a message containing characters that need escaping.
        Goal: A broken data line would hide the error instead of reporting it.
        """
        payload = self._parse(format_stream_error_chunk(RuntimeError('bad "value"\nline two')))
        
        assert payload["error"]["message"] == 'bad "value"\nline two'
    
    def test_non_integer_status_code_falls_back_to_500(self):
        """
        What it does: Formats an exception whose status_code attribute is not a number.
        Goal: `code` must always be an integer.
        """
        error = RuntimeError("x")
        error.status_code = "oops"
        
        assert self._parse(format_stream_error_chunk(error))["error"]["code"] == 500


# ==================================================================================================
# Tests for dropping tool calls whose arguments were cut off upstream
# ==================================================================================================

class TestStreamingOpenaiTruncatedToolCalls:
    """Tests for replacing a truncated tool call with a notice."""

    @staticmethod
    def _call(call_id: str, name: str, truncated: bool) -> dict:
        """
        Builds a tool call as the parser hands it over.

        Args:
            call_id: Tool call id
            name: Tool name
            truncated: Whether the parser detected cut-off arguments

        Returns:
            Tool call dictionary
        """
        call = {
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": json.dumps({"id": call_id})},
        }
        if truncated:
            call["_truncation_detected"] = True
            call["_truncation_info"] = {"size_bytes": 10, "reason": "missing closing brace"}
        return call

    @staticmethod
    def _stream_of(*calls: dict, text: str = "Writing the file."):
        """
        Builds a stand-in for parse_kiro_stream.

        Args:
            calls: Tool calls the stream ends with
            text: Text before them, may be empty

        Returns:
            Async generator function
        """
        async def stream(*args, **kwargs):
            if text:
                yield KiroEvent(type="content", content=text)
            for call in calls:
                yield KiroEvent(type="tool_use", tool_use=call)
            yield KiroEvent(type="usage", usage=1)
        return stream

    async def _run(self, stream, http_client, response, cache, auth) -> tuple:
        """
        Streams to OpenAI format and splits what the client receives.

        Args:
            stream: Replacement for parse_kiro_stream
            http_client: Mocked HTTP client
            response: Mocked response
            cache: Mocked model cache
            auth: Mocked auth manager

        Returns:
            (text, tool calls, finish reason)
        """
        text, calls, finish = "", [], None
        with patch("kiro.streaming_openai.parse_kiro_stream", stream):
            async for chunk in stream_kiro_to_openai(http_client, response, "claude-sonnet-4", cache, auth):
                if not chunk.startswith("data: {"):
                    continue
                for choice in json.loads(chunk[len("data: "):]).get("choices", []):
                    text += choice["delta"].get("content") or ""
                    calls += choice["delta"].get("tool_calls") or []
                    finish = choice.get("finish_reason") or finish
        return text, calls, finish

    @pytest.mark.asyncio
    @pytest.mark.parametrize("text", ["Writing the file.", ""])
    async def test_truncated_call_is_replaced_by_a_notice(
        self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager, text
    ):
        """
        What it does: Ends the stream with a truncated tool call, with and without text before it.
        Goal: Ensure the call is not forwarded and the reason is given.
        """
        print("Setup: One truncated call...")
        stream = self._stream_of(self._call("call_1", "write_file", True), text=text)

        print("Action: Streaming to OpenAI format...")
        received, calls, finish = await self._run(
            stream, mock_http_client, mock_response, mock_model_cache, mock_auth_manager
        )

        print(f"Received text={received!r}, calls={calls}, finish={finish}")
        assert calls == []
        assert received.startswith(text)
        assert "[API Limitation]" in received
        assert "`write_file`" in received
        assert finish != "tool_calls"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("truncated_first", [True, False])
    async def test_sound_call_beside_a_truncated_one_is_forwarded(
        self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager, truncated_first
    ):
        """
        What it does: Mixes a sound and a truncated call in both orders.
        Goal: Ensure only the truncated one is dropped and indexes start at zero.
        """
        print("Setup: A sound and a truncated call...")
        pair = [self._call("bad", "write_file", True), self._call("good", "read_file", False)]
        stream = self._stream_of(*(pair if truncated_first else pair[::-1]))

        print("Action: Streaming to OpenAI format...")
        received, calls, finish = await self._run(
            stream, mock_http_client, mock_response, mock_model_cache, mock_auth_manager
        )

        print(f"Received calls={calls}, finish={finish}")
        assert [(call["index"], call["id"]) for call in calls] == [(0, "good")]
        assert "`write_file`" in received
        assert "read_file" not in received
        assert finish == "tool_calls"

    @pytest.mark.asyncio
    async def test_several_truncated_calls_give_one_notice(
        self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager
    ):
        """
        What it does: Truncates three calls of two tools.
        Goal: Ensure one notice names each tool once, sorted.
        """
        print("Setup: Three truncated calls...")
        stream = self._stream_of(
            self._call("1", "write_file", True),
            self._call("2", "edit_file", True),
            self._call("3", "write_file", True),
        )

        print("Action: Streaming to OpenAI format...")
        received, calls, _ = await self._run(
            stream, mock_http_client, mock_response, mock_model_cache, mock_auth_manager
        )

        print(f"Received text={received!r}")
        assert calls == []
        assert received.count("[API Limitation]") == 1
        assert "`edit_file, write_file`" in received

    @pytest.mark.asyncio
    async def test_sound_calls_get_no_notice(
        self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager
    ):
        """
        What it does: Streams only sound calls.
        Goal: Ensure the response is left as it was.
        """
        print("Setup: Two sound calls...")
        stream = self._stream_of(self._call("1", "read_file", False), self._call("2", "list_dir", False))

        print("Action: Streaming to OpenAI format...")
        received, calls, finish = await self._run(
            stream, mock_http_client, mock_response, mock_model_cache, mock_auth_manager
        )

        print(f"Received text={received!r}, calls={calls}")
        assert received == "Writing the file."
        assert [call["id"] for call in calls] == ["1", "2"]
        assert finish == "tool_calls"

    @pytest.mark.asyncio
    async def test_non_streaming_response_gets_the_same_result(
        self, mock_http_client, mock_response, mock_model_cache, mock_auth_manager
    ):
        """
        What it does: Collects a whole response that had a truncated call.
        Goal: Ensure the non-streaming path drops the call and carries the notice.
        """
        print("Setup: One truncated call, non-streaming...")
        stream = self._stream_of(self._call("call_1", "write_file", True))

        print("Action: Collecting the response...")
        with patch("kiro.streaming_openai.parse_kiro_stream", stream):
            result = await collect_stream_response(
                mock_http_client, mock_response, "claude-sonnet-4", mock_model_cache, mock_auth_manager
            )

        message = result["choices"][0]["message"]
        print(f"Received message={message}")
        assert not message.get("tool_calls")
        assert "[API Limitation]" in message["content"]
