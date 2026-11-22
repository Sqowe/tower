# -*- coding: utf-8 -*-

# Kiro Gateway
# https://github.com/jwadow/kiro-gateway
# Copyright (C) 2025 Jwadow
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.

"""
Core streaming logic for parsing Kiro API responses.

This module contains shared logic used by both OpenAI and Anthropic streaming:
- KiroEvent dataclass for unified events
- Kiro SSE stream parsing
- Full response collection
- First token timeout handling

The core layer provides a unified interface that API-specific formatters use
to convert Kiro events to their respective SSE formats.
"""

import asyncio
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, AsyncGenerator, Callable, Awaitable, Dict, List, Optional, Tuple

import httpx
from loguru import logger

from kiro.parsers import AwsEventStreamParser, parse_bracket_tool_calls, deduplicate_tool_calls
from kiro.config import (
    FIRST_TOKEN_TIMEOUT,
    FIRST_TOKEN_MAX_RETRIES,
    FAKE_REASONING_ENABLED,
    FAKE_REASONING_HANDLING,
)
from kiro.thinking_parser import ThinkingParser

if TYPE_CHECKING:
    from kiro.cache import ModelInfoCache

# Import debug_logger for logging
try:
    from kiro.debug_logger import debug_logger
except ImportError:
    debug_logger = None


# ==================================================================================================
# Data Classes
# ==================================================================================================

@dataclass
class KiroEvent:
    """
    Unified event from Kiro API stream.
    
    This format is API-agnostic and can be converted to both OpenAI and Anthropic formats.
    
    Attributes:
        type: Event type (content, thinking, thinking_signature, tool_use, usage,
            context_usage, stop)
        content: Text content (for content events)
        thinking_content: Thinking/reasoning content (for thinking events)
        tool_use: Tool use data (for tool_use events)
        usage: Usage/metering data (for usage events)
        context_usage_percentage: Context usage percentage (for context_usage events)
        is_first_thinking_chunk: Whether this is the first thinking chunk
        is_last_thinking_chunk: Whether this is the last thinking chunk
        thinking_is_native: True when the thinking content is the model's own reasoning
            sent by Kiro, False when it was extracted from tags by fake reasoning
        thinking_signature: Signature closing a native reasoning block
            (for thinking_signature events)
        stop_reason: Kiro's stop reason, e.g. END_TURN, TOOL_USE, CONTENT_FILTERED
            (for stop events)
        refusal: {"category": ..., "explanation": ...} when Kiro declined the request
            (for stop events)
    """
    type: str
    content: Optional[str] = None
    thinking_content: Optional[str] = None
    tool_use: Optional[Dict[str, Any]] = None
    usage: Optional[Dict[str, Any]] = None
    context_usage_percentage: Optional[float] = None
    is_first_thinking_chunk: bool = False
    is_last_thinking_chunk: bool = False
    thinking_is_native: bool = False
    thinking_signature: Optional[str] = None
    stop_reason: Optional[str] = None
    refusal: Optional[Dict[str, str]] = None


@dataclass
class StreamResult:
    """
    Result of collecting a complete stream response.
    
    Attributes:
        content: Full text content
        thinking_content: Full thinking/reasoning content
        tool_calls: List of tool calls
        usage: Usage information
        context_usage_percentage: Context usage percentage from Kiro API
        thinking_is_native: True when the thinking content is the model's own reasoning
        thinking_signature: Signature of the native reasoning block, if Kiro sent one
        stop_reason: Kiro's stop reason, if Kiro sent one
        refusal: {"category": ..., "explanation": ...} when Kiro declined the request
    """
    content: str = ""
    thinking_content: str = ""
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    usage: Optional[Dict[str, Any]] = None
    context_usage_percentage: Optional[float] = None
    thinking_is_native: bool = False
    thinking_signature: Optional[str] = None
    stop_reason: Optional[str] = None
    refusal: Optional[Dict[str, str]] = None


class FirstTokenTimeoutError(Exception):
    """Exception raised when first token timeout occurs."""
    pass


class KiroStreamError(Exception):
    """
    Exception raised when Kiro reports a failure inside the response stream.
    
    Kiro answers HTTP 200 and can still fail afterwards: the failure then arrives as a
    frame of the stream. Raising it makes the client see an error instead of a response
    that silently ends.
    
    Attributes:
        exception_type: Kiro's name for the failure (e.g. "throttlingException")
        upstream_message: Kiro's message for the failure
    """
    
    def __init__(self, exception_type: str, upstream_message: str):
        """
        Initializes the error.
        
        Args:
            exception_type: Kiro's name for the failure
            upstream_message: Kiro's message for the failure
        """
        self.exception_type = exception_type
        self.upstream_message = upstream_message
        details = f": {upstream_message}" if upstream_message else ""
        super().__init__(f"Kiro reported an error while responding ({exception_type}){details}")


# ==================================================================================================
# Refusals
# ==================================================================================================

# Kiro's stop reason for a request it declined to answer
STOP_REASON_CONTENT_FILTERED = "CONTENT_FILTERED"

# Text used when Kiro declines without explaining
DEFAULT_REFUSAL_EXPLANATION = "The model declined to answer this request."


def format_refusal_message(refusal: Dict[str, str]) -> str:
    """
    Builds the text shown to a user when Kiro declined the request.
    
    Kiro's own explanation comes first, because it tells the user what to do next; the
    category follows, because it tells what triggered the refusal.
    
    Args:
        refusal: {"category": ..., "explanation": ...} from a stop event
    
    Returns:
        Message for the user
    
    Example:
        >>> format_refusal_message({"category": "CYBER", "explanation": "Cannot continue."})
        'Cannot continue. (Kiro refusal category: CYBER)'
    """
    explanation = (refusal.get("explanation") or "").strip() or DEFAULT_REFUSAL_EXPLANATION
    category = (refusal.get("category") or "").strip()
    return f"{explanation} (Kiro refusal category: {category})" if category else explanation


# ==================================================================================================
# Kiro Stream Parsing
# ==================================================================================================

async def parse_kiro_stream(
    response: httpx.Response,
    first_token_timeout: float = FIRST_TOKEN_TIMEOUT,
    enable_thinking_parser: bool = True
) -> AsyncGenerator[KiroEvent, None]:
    """
    Parses Kiro SSE stream and yields unified events, with echoed-filler suppression.

    Thin wrapper over _parse_kiro_stream_raw() that pipes events through
    _strip_echoed_filler(), so a lone "." the model echoes before tool calls never
    reaches the client. All callers (both adapters + the non-streaming collector) go
    through here, so they all inherit the suppression.

    Args:
        response: HTTP response with data stream
        first_token_timeout: First token wait timeout (seconds)
        enable_thinking_parser: Whether to enable thinking block parsing

    Yields:
        KiroEvent objects representing stream events

    Raises:
        FirstTokenTimeoutError: If first token not received within timeout
    """
    async for event in _strip_echoed_filler(
        _parse_kiro_stream_raw(response, first_token_timeout, enable_thinking_parser)
    ):
        yield event


async def _strip_echoed_filler(
    events: AsyncGenerator[KiroEvent, None]
) -> AsyncGenerator[KiroEvent, None]:
    """
    Suppresses a leading run of filler-only ("."/whitespace) content when the turn also
    contains a tool call.

    Why: to satisfy Kiro's non-empty-content requirement, empty turns are sent with
    content = EMPTY_CONTENT_PLACEHOLDER (".") in the request history. When every tool-call
    turn carries ".", the model learns the pattern and echoes a lone "." as its own text
    before each tool call — which would surface as visible assistant output in the client.

    Rule: buffer leading content while it is only dots/whitespace. Flush it verbatim the
    moment any real character arrives (so legitimate text starting with "." — e.g.
    ".gitignore" — is preserved). If a tool_use event arrives while only filler is buffered,
    drop the filler (it was the echo). If the stream ends with only filler buffered and no
    tool_use was seen, flush it (a genuine, if odd, dots-only reply). Once real content is
    emitted, everything passes through untouched, including text after a tool call.
    """
    _FILLER_CHARS = set(". \t\n\r")

    held = []          # buffered leading content events, filler-only so far
    held_text = ""
    decided = False    # True once real content is emitted or the buffer is resolved

    async for event in events:
        if not decided and event.type == "content" and event.content:
            held.append(event)
            held_text += event.content
            if all(ch in _FILLER_CHARS for ch in held_text):
                logger.info(f"[filler-debug] buffering filler-only content: {held_text!r}")  # TEMP diagnostic
                continue  # still filler-only — keep buffering
            # Real content appeared — flush the buffer and stop intercepting.
            if len(held) > 1 or held_text != event.content:
                logger.info(f"[filler-debug] real content after filler -> flushing {held_text!r}")  # TEMP diagnostic
            for held_event in held:
                yield held_event
            held = []
            decided = True
            continue

        if not decided and event.type == "tool_use":
            # Tool call for a turn whose only text so far is filler → drop the echoed "."
            if held:
                logger.info(f"[filler-debug] tool_use after filler -> DROPPING {held_text!r}")  # TEMP diagnostic
            else:
                logger.info("[filler-debug] tool_use with no buffered filler")  # TEMP diagnostic
            held = []
            decided = True
            yield event
            continue

        yield event

    # Stream ended with only filler buffered and no tool_use — genuine dots-only reply.
    if held and not decided:
        logger.info(f"[filler-debug] stream end, no tool_use -> keeping filler {held_text!r}")  # TEMP diagnostic
        for held_event in held:
            yield held_event


async def _parse_kiro_stream_raw(
    response: httpx.Response,
    first_token_timeout: float = FIRST_TOKEN_TIMEOUT,
    enable_thinking_parser: bool = True
) -> AsyncGenerator[KiroEvent, None]:
    """
    Parses Kiro SSE stream and yields unified events (no filler suppression).

    This is the core parsing function that converts Kiro's AWS SSE format
    into unified KiroEvent objects that can be formatted for any API.

    Args:
        response: HTTP response with data stream
        first_token_timeout: First token wait timeout (seconds)
        enable_thinking_parser: Whether to enable thinking block parsing

    Yields:
        KiroEvent objects representing stream events

    Raises:
        FirstTokenTimeoutError: If first token not received within timeout
    """
    parser = AwsEventStreamParser()
    first_token_received = False
    
    # Initialize thinking parser if fake reasoning is enabled
    thinking_parser: Optional[ThinkingParser] = None
    if FAKE_REASONING_ENABLED and enable_thinking_parser:
        thinking_parser = ThinkingParser(handling_mode=FAKE_REASONING_HANDLING)
        logger.debug(f"Thinking parser initialized with mode: {FAKE_REASONING_HANDLING}")
    
    try:
        # Create iterator for reading bytes
        byte_iterator = response.aiter_bytes()
        
        # Wait for first chunk with timeout
        try:
            logger.debug(f"Waiting for first token (timeout={first_token_timeout}s)...")
            first_byte_chunk = await asyncio.wait_for(
                byte_iterator.__anext__(),
                timeout=first_token_timeout
            )
            logger.debug("First token received")
        except asyncio.TimeoutError:
            logger.warning(f"[FirstTokenTimeout] Model did not respond within {first_token_timeout}s")
            raise FirstTokenTimeoutError(f"No response within {first_token_timeout} seconds")
        except StopAsyncIteration:
            # Empty response - this is normal, just finish
            logger.debug("Empty response from Kiro API")
            return
        
        # Process first chunk
        if debug_logger:
            debug_logger.log_raw_chunk(first_byte_chunk)
        
        async for event in _process_chunk(parser, first_byte_chunk, thinking_parser):
            if event.type == "content" or event.type == "thinking":
                first_token_received = True
            yield event
        
        # Continue reading remaining chunks
        async for chunk in byte_iterator:
            if debug_logger:
                debug_logger.log_raw_chunk(chunk)
            
            async for event in _process_chunk(parser, chunk, thinking_parser):
                yield event
        
        # A character still waiting for bytes that never came is shown, not lost silently
        async for event in _convert_parser_events(parser.finish(), thinking_parser):
            yield event

        # Finalize thinking parser and yield any remaining content
        if thinking_parser:
            final_result = thinking_parser.finalize()
            
            if final_result.thinking_content:
                processed_thinking = thinking_parser.process_for_output(
                    final_result.thinking_content,
                    final_result.is_first_thinking_chunk,
                    final_result.is_last_thinking_chunk,
                )
                if processed_thinking:
                    yield KiroEvent(
                        type="thinking",
                        thinking_content=processed_thinking,
                        is_first_thinking_chunk=final_result.is_first_thinking_chunk,
                        is_last_thinking_chunk=final_result.is_last_thinking_chunk,
                    )
            
            if final_result.regular_content:
                yield KiroEvent(type="content", content=final_result.regular_content)
            
            if thinking_parser.found_thinking_block:
                logger.debug("Thinking block processing completed")
        
        # Check bracket-style tool calls in accumulated content
        all_tool_calls = parser.get_tool_calls()
        # Note: bracket tool calls are checked by the caller using full content
        
        # Yield tool calls if any
        for tc in all_tool_calls:
            yield KiroEvent(type="tool_use", tool_use=tc)
            
    except FirstTokenTimeoutError:
        raise
    except GeneratorExit:
        logger.debug("Client disconnected (GeneratorExit)")
        raise
    except Exception as e:
        error_type = type(e).__name__
        error_msg = str(e) if str(e) else "(empty message)"
        logger.error(f"Error during stream parsing: [{error_type}] {error_msg}", exc_info=True)
        raise


async def _process_chunk(
    parser: AwsEventStreamParser,
    chunk: bytes,
    thinking_parser: Optional[ThinkingParser]
) -> AsyncGenerator[KiroEvent, None]:
    """
    Process a single chunk from Kiro stream.
    
    Args:
        parser: AWS event stream parser
        chunk: Raw bytes chunk
        thinking_parser: Optional thinking parser for fake reasoning
    
    Yields:
        KiroEvent objects
    """
    async for event in _convert_parser_events(parser.feed(chunk), thinking_parser):
        yield event


async def _convert_parser_events(
    events: List[Dict[str, Any]],
    thinking_parser: Optional[ThinkingParser]
) -> AsyncGenerator[KiroEvent, None]:
    """
    Converts parser events into KiroEvent objects.
    
    Args:
        events: Events from AwsEventStreamParser.feed() or finish()
        thinking_parser: Optional thinking parser for fake reasoning

    Yields:
        KiroEvent objects

    Raises:
        KiroStreamError: If an event reports a failure inside the stream
    """
    for event in events:
        if event["type"] == "content":
            content = event["data"]
            
            # Process through thinking parser if enabled
            if thinking_parser:
                parse_result = thinking_parser.feed(content)
                
                # Yield thinking content if any
                if parse_result.thinking_content:
                    processed_thinking = thinking_parser.process_for_output(
                        parse_result.thinking_content,
                        parse_result.is_first_thinking_chunk,
                        parse_result.is_last_thinking_chunk,
                    )
                    if processed_thinking:
                        yield KiroEvent(
                            type="thinking",
                            thinking_content=processed_thinking,
                            is_first_thinking_chunk=parse_result.is_first_thinking_chunk,
                            is_last_thinking_chunk=parse_result.is_last_thinking_chunk,
                        )
                
                # Yield regular content if any
                if parse_result.regular_content:
                    yield KiroEvent(type="content", content=parse_result.regular_content)
            else:
                # No thinking parser - pass through as-is
                yield KiroEvent(type="content", content=content)
        
        elif event["type"] == "reasoning":
            # The model's own reasoning, sent by Kiro as separate frames
            yield KiroEvent(type="thinking", thinking_content=event["data"], thinking_is_native=True)
        
        elif event["type"] == "reasoning_signature":
            yield KiroEvent(type="thinking_signature", thinking_signature=event["data"])
        
        elif event["type"] == "stop":
            yield KiroEvent(
                type="stop",
                stop_reason=event["data"].get("stop_reason"),
                refusal=event["data"].get("refusal"),
            )
        
        elif event["type"] == "exception":
            failure = event["data"]
            logger.error(
                f"Kiro reported a failure inside the response stream: "
                f"{failure.get('exception_type')}: {failure.get('message')}"
            )
            raise KiroStreamError(failure.get("exception_type") or "unknown", failure.get("message") or "")
        
        elif event["type"] == "usage":
            yield KiroEvent(type="usage", usage=event["data"])
        
        elif event["type"] == "context_usage":
            yield KiroEvent(type="context_usage", context_usage_percentage=event["data"])


# ==================================================================================================
# Full Response Collection
# ==================================================================================================

async def collect_stream_to_result(
    response: httpx.Response,
    first_token_timeout: float = FIRST_TOKEN_TIMEOUT,
    enable_thinking_parser: bool = True
) -> StreamResult:
    """
    Collects full response from Kiro stream.
    
    This function consumes the entire stream and returns a StreamResult
    with all accumulated data.
    
    Args:
        response: HTTP response with stream
        first_token_timeout: First token wait timeout
        enable_thinking_parser: Whether to enable thinking block parsing
    
    Returns:
        StreamResult with full content, thinking, tool calls, and usage
    """
    result = StreamResult()
    full_content_for_bracket_tools = ""
    
    async for event in parse_kiro_stream(response, first_token_timeout, enable_thinking_parser):
        if event.type == "content" and event.content:
            result.content += event.content
            full_content_for_bracket_tools += event.content
        elif event.type == "thinking" and event.thinking_content:
            result.thinking_content += event.thinking_content
            full_content_for_bracket_tools += event.thinking_content
            if event.thinking_is_native:
                result.thinking_is_native = True
        elif event.type == "thinking_signature" and event.thinking_signature:
            result.thinking_signature = event.thinking_signature
        elif event.type == "stop":
            result.stop_reason = event.stop_reason
            result.refusal = event.refusal
        elif event.type == "tool_use" and event.tool_use:
            result.tool_calls.append(event.tool_use)
        elif event.type == "usage" and event.usage:
            result.usage = event.usage
        elif event.type == "context_usage" and event.context_usage_percentage is not None:
            result.context_usage_percentage = event.context_usage_percentage
    
    # Check for bracket-style tool calls in full content
    bracket_tool_calls = parse_bracket_tool_calls(full_content_for_bracket_tools)
    if bracket_tool_calls:
        result.tool_calls = deduplicate_tool_calls(result.tool_calls + bracket_tool_calls)
    
    return result


# ==================================================================================================
# Token Counting Utilities
# ==================================================================================================

def calculate_tokens_from_context_usage(
    context_usage_percentage: Optional[float],
    completion_tokens: int,
    model_cache: "ModelInfoCache",
    model: str
) -> Tuple[int, int, str, str]:
    """
    Calculate token counts from Kiro's context usage percentage.
    
    Args:
        context_usage_percentage: Context usage percentage from Kiro API
        completion_tokens: Number of completion tokens (counted via tiktoken)
        model_cache: Model cache for getting max input tokens
        model: Model name
    
    Returns:
        Tuple of (prompt_tokens, total_tokens, prompt_source, total_source)
    """
    if context_usage_percentage is not None and context_usage_percentage > 0:
        max_input_tokens = model_cache.get_max_input_tokens(model)
        total_tokens = int((context_usage_percentage / 100) * max_input_tokens)
        prompt_tokens = max(0, total_tokens - completion_tokens)
        return prompt_tokens, total_tokens, "subtraction", "API Kiro"
    
    # Fallback: no context usage data
    return 0, completion_tokens, "unknown", "tiktoken"


# ==================================================================================================
# First Token Retry Logic
# ==================================================================================================

async def stream_with_first_token_retry(
    make_request: Callable[[], Awaitable[httpx.Response]],
    stream_processor: Callable[[httpx.Response], AsyncGenerator[str, None]],
    initial_response: Optional[httpx.Response] = None,
    max_retries: int = FIRST_TOKEN_MAX_RETRIES,
    first_token_timeout: float = FIRST_TOKEN_TIMEOUT,
    on_http_error: Optional[Callable[[int, str], Exception]] = None,
    on_all_retries_failed: Optional[Callable[[int, float], Exception]] = None,
) -> AsyncGenerator[str, None]:
    """
    Generic streaming with automatic retry on first token timeout.
    
    If model doesn't respond within first_token_timeout seconds,
    request is cancelled and a new one is made. Maximum max_retries attempts.
    
    This is seamless for user - they just see a delay,
    but eventually get a response (or error after all attempts).
    
    Args:
        make_request: Function to create new HTTP request (returns httpx.Response)
        stream_processor: Function that processes response and yields SSE strings.
                         Must use parse_kiro_stream internally for timeout handling.
        initial_response: Optional pre-validated response to use on first attempt.
                         If provided, make_request is only called on retries.
                         This allows reusing an already-opened HTTP 200 response.
        max_retries: Maximum number of attempts
        first_token_timeout: First token wait timeout (seconds)
        on_http_error: Optional callback to create exception for HTTP errors.
                      Receives (status_code, error_text), returns Exception.
                      If None, raises generic Exception.
        on_all_retries_failed: Optional callback to create exception when all retries fail.
                              Receives (max_retries, timeout), returns Exception.
                              If None, raises generic Exception.
    
    Yields:
        Strings in SSE format (format depends on stream_processor)
    
    Raises:
        Exception from on_http_error or on_all_retries_failed callbacks
    
    Example:
        >>> async def make_req():
        ...     return await http_client.request_with_retry("POST", url, payload, stream=True)
        >>> async def process(response):
        ...     async for chunk in stream_kiro_to_openai(response, ...):
        ...         yield chunk
        >>> # With initial response (reuse already-validated 200 response)
        >>> response = await make_req()
        >>> async for chunk in stream_with_first_token_retry(make_req, process, initial_response=response):
        ...     print(chunk)
    """
    last_error: Optional[Exception] = None
    
    for attempt in range(max_retries):
        response: Optional[httpx.Response] = None
        try:
            # Make request
            if attempt > 0:
                logger.warning(f"Retry attempt {attempt + 1}/{max_retries} after first token timeout")
            
            # On first attempt, reuse initial_response if provided
            if attempt == 0 and initial_response is not None:
                response = initial_response
                logger.debug("Reusing initial response for first attempt")
            else:
                response = await make_request()
            
            if response.status_code != 200:
                # Error from API - close response and raise exception
                try:
                    error_content = await response.aread()
                    error_text = error_content.decode('utf-8', errors='replace')
                except Exception:
                    error_text = "Unknown error"
                
                try:
                    await response.aclose()
                except Exception:
                    pass
                
                logger.error(f"Error from Kiro API: {response.status_code} - {error_text}")
                
                if on_http_error:
                    raise on_http_error(response.status_code, error_text)
                else:
                    raise Exception(f"Upstream API error ({response.status_code}): {error_text}")
            
            # Try to stream with first token timeout
            async for chunk in stream_processor(response):
                yield chunk
            
            # Successfully completed - exit
            return
            
        except FirstTokenTimeoutError as e:
            last_error = e
            logger.warning(
                f"[FirstTokenTimeout] Attempt {attempt + 1}/{max_retries} failed - "
                f"model did not respond within {first_token_timeout}s"
            )
            
            # Close current response if open
            if response:
                try:
                    await response.aclose()
                except Exception:
                    pass
            
            # Continue to next attempt
            continue
            
        except Exception as e:
            # Other errors - no retry, propagate
            # Use positional argument to avoid loguru interpreting curly braces in error message as format placeholders
            # f-string with repr() doesn't work because loguru still sees {type} inside the string
            error_msg = str(e) if str(e) else "(empty message)"
            logger.error("Unexpected error during streaming: {}", error_msg, exc_info=True)
            if response:
                try:
                    await response.aclose()
                except Exception:
                    pass
            raise
    
    # All attempts exhausted - raise error
    logger.error(
        f"[FirstTokenTimeout] All {max_retries} attempts exhausted - "
        f"model never responded within {first_token_timeout}s per attempt"
    )
    
    if on_all_retries_failed:
        raise on_all_retries_failed(max_retries, first_token_timeout)
    else:
        raise Exception(
            f"Model did not respond within {first_token_timeout}s after {max_retries} attempts. "
            "Please try again."
        )