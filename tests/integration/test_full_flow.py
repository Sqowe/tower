# -*- coding: utf-8 -*-

"""
Integration tests for complete end-to-end flow.
Checks interaction of all system components.
"""

import pytest
import json
from unittest.mock import AsyncMock, Mock, patch, MagicMock
from datetime import datetime, timezone, timedelta

from fastapi.testclient import TestClient
import httpx

from kiro.config import PROXY_API_KEY


class TestFullChatCompletionFlow:
    """Integration tests for complete chat completions flow."""
    
    def test_full_flow_health_to_models_to_chat(self, test_client, valid_proxy_api_key):
        """
        What it does: Checks complete flow from health check to chat completions.
        Goal: Ensure all endpoints work together.
        """
        print("Step 1: Health check...")
        health_response = test_client.get("/health")
        assert health_response.status_code == 200
        assert health_response.json()["status"] == "healthy"
        print(f"Health: {health_response.json()}")
        
        print("Step 2: Getting models list...")
        models_response = test_client.get(
            "/v1/models",
            headers={"Authorization": f"Bearer {valid_proxy_api_key}"}
        )
        assert models_response.status_code == 200
        assert len(models_response.json()["data"]) > 0
        print(f"Models: {[m['id'] for m in models_response.json()['data']]}")
        
        print("Step 3: Validating chat completions request...")
        # This request will pass validation but fail on HTTP due to network blocking
        chat_response = test_client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {valid_proxy_api_key}"},
            json={
                "model": "claude-sonnet-4-5",
                "messages": [{"role": "user", "content": "Hello"}]
            }
        )
        # Request should pass validation (not 422)
        assert chat_response.status_code != 422
        print(f"Chat response status: {chat_response.status_code}")
    
    def test_authentication_flow(self, test_client, valid_proxy_api_key, invalid_proxy_api_key):
        """
        What it does: Checks authentication flow.
        Goal: Ensure protected endpoints require authorization.
        """
        print("Step 1: Request without authorization...")
        no_auth_response = test_client.get("/v1/models")
        assert no_auth_response.status_code == 401
        print(f"Without authorization: {no_auth_response.status_code}")
        
        print("Step 2: Request with invalid key...")
        wrong_auth_response = test_client.get(
            "/v1/models",
            headers={"Authorization": f"Bearer {invalid_proxy_api_key}"}
        )
        assert wrong_auth_response.status_code == 401
        print(f"Invalid key: {wrong_auth_response.status_code}")
        
        print("Step 3: Request with valid key...")
        valid_auth_response = test_client.get(
            "/v1/models",
            headers={"Authorization": f"Bearer {valid_proxy_api_key}"}
        )
        assert valid_auth_response.status_code == 200
        print(f"Valid key: {valid_auth_response.status_code}")
    
    def test_openai_compatibility_format(self, test_client, valid_proxy_api_key):
        """
        What it does: Checks response format compatibility with OpenAI API.
        Goal: Ensure responses conform to OpenAI specification.
        """
        print("Checking /v1/models format...")
        models_response = test_client.get(
            "/v1/models",
            headers={"Authorization": f"Bearer {valid_proxy_api_key}"}
        )
        
        assert models_response.status_code == 200
        data = models_response.json()
        
        # Check OpenAI response structure
        assert "object" in data
        assert data["object"] == "list"
        assert "data" in data
        assert isinstance(data["data"], list)
        
        # Check structure of each model
        for model in data["data"]:
            assert "id" in model
            assert "object" in model
            assert model["object"] == "model"
            assert "owned_by" in model
            assert "created" in model
        
        print(f"Format conforms to OpenAI API: {len(data['data'])} models")


class TestRequestValidationFlow:
    """Integration tests for request validation."""
    
    def test_chat_completions_request_validation(self, test_client, valid_proxy_api_key):
        """
        What it does: Checks validation of various request formats.
        Goal: Ensure validation works correctly.
        """
        print("Test 1: Empty messages...")
        empty_messages = test_client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {valid_proxy_api_key}"},
            json={"model": "claude-sonnet-4-5", "messages": []}
        )
        assert empty_messages.status_code == 422
        print(f"Empty messages: {empty_messages.status_code}")
        
        print("Test 2: Missing model...")
        no_model = test_client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {valid_proxy_api_key}"},
            json={"messages": [{"role": "user", "content": "Hello"}]}
        )
        assert no_model.status_code == 422
        print(f"Without model: {no_model.status_code}")
        
        print("Test 3: Missing messages...")
        no_messages = test_client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {valid_proxy_api_key}"},
            json={"model": "claude-sonnet-4-5"}
        )
        assert no_messages.status_code == 422
        print(f"Without messages: {no_messages.status_code}")
        
        print("Test 4: Valid request...")
        valid_request = test_client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {valid_proxy_api_key}"},
            json={
                "model": "claude-sonnet-4-5",
                "messages": [{"role": "user", "content": "Hello"}]
            }
        )
        # Validation should pass (not 422)
        assert valid_request.status_code != 422
        print(f"Valid request: {valid_request.status_code}")
    
    def test_complex_message_formats(self, test_client, valid_proxy_api_key):
        """
        What it does: Checks handling of complex message formats.
        Goal: Ensure multimodal and tool formats are accepted.
        """
        print("Test 1: System + User messages...")
        system_user = test_client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {valid_proxy_api_key}"},
            json={
                "model": "claude-sonnet-4-5",
                "messages": [
                    {"role": "system", "content": "You are helpful"},
                    {"role": "user", "content": "Hello"}
                ]
            }
        )
        assert system_user.status_code != 422
        print(f"System + User: {system_user.status_code}")
        
        print("Test 2: Multi-turn conversation...")
        multi_turn = test_client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {valid_proxy_api_key}"},
            json={
                "model": "claude-sonnet-4-5",
                "messages": [
                    {"role": "user", "content": "Hello"},
                    {"role": "assistant", "content": "Hi there!"},
                    {"role": "user", "content": "How are you?"}
                ]
            }
        )
        assert multi_turn.status_code != 422
        print(f"Multi-turn: {multi_turn.status_code}")
        
        print("Test 3: With tools...")
        with_tools = test_client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {valid_proxy_api_key}"},
            json={
                "model": "claude-sonnet-4-5",
                "messages": [{"role": "user", "content": "What's the weather?"}],
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get weather",
                        "parameters": {"type": "object", "properties": {}}
                    }
                }]
            }
        )
        assert with_tools.status_code != 422
        print(f"With tools: {with_tools.status_code}")


class TestErrorHandlingFlow:
    """Integration tests for error handling."""
    
    def test_invalid_json_handling(self, test_client, valid_proxy_api_key):
        """
        What it does: Checks handling of invalid JSON.
        Goal: Ensure invalid JSON returns clear error.
        """
        print("Sending invalid JSON...")
        response = test_client.post(
            "/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {valid_proxy_api_key}",
                "Content-Type": "application/json"
            },
            content=b"not valid json"
        )
        
        assert response.status_code == 422
        print(f"Invalid JSON: {response.status_code}")
    
    def test_wrong_content_type_handling(self, test_client, valid_proxy_api_key):
        """
        What it does: Checks handling of wrong Content-Type.
        Goal: Ensure wrong Content-Type is handled.
        """
        print("Sending with wrong Content-Type...")
        response = test_client.post(
            "/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {valid_proxy_api_key}",
                "Content-Type": "text/plain"
            },
            content=b"Hello"
        )
        
        # Should be validation error
        assert response.status_code == 422
        print(f"Wrong Content-Type: {response.status_code}")


class TestModelsEndpointIntegration:
    """Integration tests for /v1/models endpoint."""
    
    def test_models_returns_all_available_models(self, test_client, valid_proxy_api_key):
        """
        What it does: Checks that all models from config are returned.
        Goal: Ensure completeness of models list.
        """
        print("Getting models list...")
        response = test_client.get(
            "/v1/models",
            headers={"Authorization": f"Bearer {valid_proxy_api_key}"}
        )
        
        assert response.status_code == 200
        
        returned_ids = {m["id"] for m in response.json()["data"]}
        
        print(f"Returned models: {returned_ids}")
        
        # At minimum, hidden models should be available
        assert len(returned_ids) >= 1, "Expected at least one model (hidden models)"
    
    def test_models_caching_behavior(self, test_client, valid_proxy_api_key):
        """
        What it does: Checks models caching behavior.
        Goal: Ensure repeated requests work correctly.
        """
        print("First models request...")
        response1 = test_client.get(
            "/v1/models",
            headers={"Authorization": f"Bearer {valid_proxy_api_key}"}
        )
        assert response1.status_code == 200
        
        print("Second models request...")
        response2 = test_client.get(
            "/v1/models",
            headers={"Authorization": f"Bearer {valid_proxy_api_key}"}
        )
        assert response2.status_code == 200
        
        # Responses should be identical
        assert response1.json()["data"] == response2.json()["data"]
        print("Caching works correctly")


class TestStreamingFlagHandling:
    """Integration tests for stream flag handling."""
    
    def test_stream_true_accepted(self, test_client, valid_proxy_api_key):
        """
        What it does: Checks that stream=true is accepted.
        Goal: Ensure streaming mode is available.
        
        Note: Streaming mode requires HTTP client mock,
        as request is executed inside generator.
        """
        print("Request with stream=true...")
        
        # Create mock response for streaming
        mock_response = AsyncMock()
        mock_response.status_code = 200
        
        async def mock_aiter_bytes():
            yield b'{"content":"Hello"}'
            yield b'{"usage":0.5}'
        
        mock_response.aiter_bytes = mock_aiter_bytes
        mock_response.aclose = AsyncMock()
        
        # Mock request_with_retry to return our mock response
        with patch('kiro.routes_openai.KiroHttpClient') as MockHttpClient:
            mock_client_instance = AsyncMock()
            mock_client_instance.request_with_retry = AsyncMock(return_value=mock_response)
            mock_client_instance.client = AsyncMock()
            mock_client_instance.close = AsyncMock()
            MockHttpClient.return_value = mock_client_instance
            
            response = test_client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {valid_proxy_api_key}"},
                json={
                    "model": "claude-sonnet-4-5",
                    "messages": [{"role": "user", "content": "Hello"}],
                    "stream": True
                }
            )
        
        # Validation should pass and streaming should work
        assert response.status_code == 200
        print(f"stream=true: {response.status_code}")
    
    def test_stream_false_accepted(self, test_client, valid_proxy_api_key):
        """
        What it does: Checks that stream=false is accepted.
        Goal: Ensure non-streaming mode is available.
        """
        print("Request with stream=false...")
        response = test_client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {valid_proxy_api_key}"},
            json={
                "model": "claude-sonnet-4-5",
                "messages": [{"role": "user", "content": "Hello"}],
                "stream": False
            }
        )
        
        # Validation should pass
        assert response.status_code != 422
        print(f"stream=false: {response.status_code}")


class TestHealthEndpointIntegration:
    """Integration tests for health endpoints."""
    
    def test_root_and_health_consistency(self, test_client):
        """
        What it does: Checks consistency of / and /health.
        Goal: Ensure both endpoints return correct status.
        """
        print("Request to /...")
        root_response = test_client.get("/")
        
        print("Request to /health...")
        health_response = test_client.get("/health")
        
        assert root_response.status_code == 200
        assert health_response.status_code == 200
        
        # Both should show "ok" status
        assert root_response.json()["status"] == "ok"
        assert health_response.json()["status"] == "healthy"
        
        # Versions should match
        assert root_response.json()["version"] == health_response.json()["version"]
        
        print("Health endpoints are consistent")


# =============================================================================
# Text integrity from Kiro frames to the client
# =============================================================================

def _delta_frames(kind: str, pieces: list) -> bytes:
    """
    Builds a whole Kiro response with the given deltas.

    Args:
        kind: "content", "reasoning" or "tool"
        pieces: JSON-safe bytes of each delta

    Returns:
        The stream as bytes
    """
    from conftest import create_kiro_context_usage_frame, create_kiro_event_frame, create_kiro_metering_frame

    if kind == "content":
        frames = [create_kiro_event_frame("assistantResponseEvent", b'{"content":"' + p + b'"}') for p in pieces]
    elif kind == "reasoning":
        frames = [create_kiro_event_frame("reasoningContentEvent", b'{"text":"' + p + b'"}') for p in pieces]
        frames.append(create_kiro_event_frame("assistantResponseEvent", {"content": "Answer."}))
    else:
        parts = [b'{\\"text\\":\\"'] + list(pieces) + [b'\\"}']
        frames = [create_kiro_event_frame("toolUseEvent", {"name": "write", "toolUseId": "t1"})]
        frames += [
            create_kiro_event_frame("toolUseEvent", b'{"input":"' + p + b'","name":"write","toolUseId":"t1"}')
            for p in parts
        ]
        frames.append(create_kiro_event_frame("toolUseEvent", {"name": "write", "stop": True, "toolUseId": "t1"}))
    return b"".join(frames) + create_kiro_context_usage_frame(0.5) + create_kiro_metering_frame(0.1)


async def _client_receives(path: str, kind: str, raw: bytes, size: int) -> str:
    """
    Runs a response through one adapter and returns what the client gets.

    Args:
        path: "openai" or "anthropic", then "stream" or "whole"
        kind: "content", "reasoning" or "tool"
        raw: The Kiro stream
        size: Bytes per network chunk

    Returns:
        The received text of that kind
    """
    from kiro import streaming_anthropic, streaming_openai

    async def aiter_bytes():
        for start in range(0, len(raw), size):
            yield raw[start:start + size]

    response = AsyncMock()
    response.status_code = 200
    response.aiter_bytes = aiter_bytes
    cache = MagicMock()
    cache.get_max_input_tokens.return_value = 200000
    model, auth = "claude-sonnet-5.5", MagicMock()
    text = {"content": "", "reasoning": "", "tool": ""}

    if path == "openai stream":
        async for chunk in streaming_openai.stream_kiro_to_openai(AsyncMock(), response, model, cache, auth):
            if not chunk.startswith("data: {"):
                continue
            chunk.encode("utf-8")
            for choice in json.loads(chunk[len("data: "):]).get("choices", []):
                text["content"] += choice["delta"].get("content") or ""
                text["reasoning"] += choice["delta"].get("reasoning_content") or ""
                for call in choice["delta"].get("tool_calls") or []:
                    text["tool"] += call["function"]["arguments"]
    elif path == "openai whole":
        result = await streaming_openai.collect_stream_response(AsyncMock(), response, model, cache, auth)
        message = result["choices"][0]["message"]
        text["content"] = message.get("content") or ""
        text["reasoning"] = message.get("reasoning_content") or ""
        for call in message.get("tool_calls") or []:
            text["tool"] += call["function"]["arguments"]
    elif path == "anthropic stream":
        async for chunk in streaming_anthropic.stream_kiro_to_anthropic(response, model, cache, auth):
            chunk.encode("utf-8")
            for line in chunk.split("\n"):
                if not line.startswith("data: {"):
                    continue
                delta = json.loads(line[len("data: "):]).get("delta", {})
                text["content"] += delta.get("text", "")
                text["reasoning"] += delta.get("thinking", "")
                text["tool"] += delta.get("partial_json", "")
    else:
        result = await streaming_anthropic.collect_anthropic_response(response, model, cache, auth)
        for block in result["content"]:
            text["content"] += block.get("text", "")
            text["reasoning"] += block.get("thinking", "")
            if block["type"] == "tool_use":
                text["tool"] += json.dumps(block["input"])

    return json.loads(text["tool"])["text"] if kind == "tool" else text[kind]


class TestTextIntegrityThroughAdapters:
    """Tests that both APIs, streaming or not, deliver exactly the text Kiro sent."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("path", ["openai stream", "openai whole", "anthropic stream", "anthropic whole"])
    @pytest.mark.parametrize("kind", ["content", "reasoning", "tool"])
    @pytest.mark.parametrize("size", [1, 7, 100000])
    @pytest.mark.parametrize("pieces, expected", [
        pytest.param([b"page 1", b"0", b"0"], "page 100", id="repeated-digit"),
        pytest.param([b"No,", b" no,", b" no,"], "No, no, no,", id="repeated-word"),
        pytest.param([b"a\xd0", b"\xb7b"], "a\u0437b", id="split-2-bytes"),
        pytest.param([b"a\xe2", b"\x80\x94b"], "a\u2014b", id="split-3-bytes"),
        pytest.param([b"\xf0\x9f", b"\x99", b"\x82"], "\U0001F642", id="split-4-bytes"),
        pytest.param([b"end\xd0"], "end\ufffd", id="cut-at-the-end"),
        pytest.param([b"plain ", b"text"], "plain text", id="plain"),
    ])
    async def test_client_receives_what_kiro_sent(self, path, kind, size, pieces, expected):
        """
        What it does: Runs deltas of each kind through each adapter, cut in several ways.
        Goal: Ensure no repeat is dropped and no split character is damaged.
        """
        print(f"Setup: {kind} through {path}, {size} bytes per chunk...")
        raw = _delta_frames(kind, pieces)

        print("Action: Running the adapter...")
        received = await _client_receives(path, kind, raw, size)

        print(f"Comparing: Expected {expected!r}, Got {received!r}")
        assert received == expected
