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
Parsers for AWS Event Stream format.

Contains classes and functions for:
- Parsing binary AWS SSE stream
- Extracting JSON events
- Processing tool calls
- Joining characters split between deltas
"""

import codecs
import json
import re
import struct
import zlib
from typing import Any, Dict, List, Optional, Set, Tuple

from loguru import logger

from kiro.utils import generate_tool_call_id


# ==================================================================================================
# AWS Event Stream Framing
# ==================================================================================================

# A frame is: prelude (total length, headers length, CRC32 of those two), headers, payload,
# CRC32 of the whole message.
EVENT_STREAM_PRELUDE_LENGTH = 12
EVENT_STREAM_MESSAGE_CRC_LENGTH = 4
EVENT_STREAM_MIN_FRAME_LENGTH = EVENT_STREAM_PRELUDE_LENGTH + EVENT_STREAM_MESSAGE_CRC_LENGTH

# Upper bound used only to tell a real prelude from arbitrary bytes. AWS caps a frame at 16 MB,
# which also guarantees that the first byte of every frame is zero.
EVENT_STREAM_MAX_FRAME_LENGTH = 16 * 1024 * 1024

# Header value type for strings - the only type Kiro uses.
EVENT_STREAM_HEADER_TYPE_STRING = 7

# Event types carried in the `:event-type` header
EVENT_TYPE_REASONING = "reasoningContentEvent"
EVENT_TYPE_METADATA = "metadataEvent"
EVENT_TYPE_METERING = "meteringEvent"

# Values of the `:message-type` header that report a failure instead of an event
EVENT_STREAM_FAILURE_MESSAGE_TYPES = ("exception", "error")


def find_matching_brace(text: str, start_pos: int) -> int:
    """
    Finds the position of the closing brace considering nesting and strings.
    
    Uses bracket counting for correct parsing of nested JSON.
    Accounts for quoted strings and escape sequences.
    
    Args:
        text: Text to search
        start_pos: Position of opening brace '{'
    
    Returns:
        Position of closing brace or -1 if not found
    
    Example:
        >>> find_matching_brace('{"a": {"b": 1}}', 0)
        14
        >>> find_matching_brace('{"a": "{}"}', 0)
        10
    """
    if start_pos >= len(text) or text[start_pos] != '{':
        return -1
    
    brace_count = 0
    in_string = False
    escape_next = False
    
    for i in range(start_pos, len(text)):
        char = text[i]
        
        if escape_next:
            escape_next = False
            continue
        
        if char == '\\' and in_string:
            escape_next = True
            continue
        
        if char == '"' and not escape_next:
            in_string = not in_string
            continue
        
        if not in_string:
            if char == '{':
                brace_count += 1
            elif char == '}':
                brace_count -= 1
                if brace_count == 0:
                    return i
    
    return -1


def parse_bracket_tool_calls(response_text: str) -> List[Dict[str, Any]]:
    """
    Parses tool calls in [Called func_name with args: {...}] format.
    
    Some models return tool calls in text format instead of
    structured JSON. This function extracts them.
    
    Args:
        response_text: Model response text
    
    Returns:
        List of tool calls in OpenAI format
    
    Example:
        >>> text = "[Called get_weather with args: {\"city\": \"London\"}]"
        >>> calls = parse_bracket_tool_calls(text)
        >>> calls[0]["function"]["name"]
        'get_weather'
    """
    if not response_text or "[Called" not in response_text:
        return []
    
    tool_calls = []
    pattern = r'\[Called\s+(\w+)\s+with\s+args:\s*'
    
    for match in re.finditer(pattern, response_text, re.IGNORECASE):
        func_name = match.group(1)
        args_start = match.end()
        
        # Find JSON start
        json_start = response_text.find('{', args_start)
        if json_start == -1:
            continue
        
        # Find JSON end considering nesting
        json_end = find_matching_brace(response_text, json_start)
        if json_end == -1:
            continue
        
        json_str = response_text[json_start:json_end + 1]
        
        try:
            args = json.loads(json_str)
            tool_call_id = generate_tool_call_id()
            # index will be added later when forming the final response
            tool_calls.append({
                "id": tool_call_id,
                "type": "function",
                "function": {
                    "name": func_name,
                    "arguments": json.dumps(args)
                }
            })
        except json.JSONDecodeError:
            logger.warning(f"Failed to parse tool call arguments: {json_str[:100]}")
    
    return tool_calls


def deduplicate_tool_calls(tool_calls: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Removes duplicate tool calls.
    
    Deduplication occurs by two criteria:
    1. By id - if there are multiple tool calls with the same id, keep the one with
       more arguments (not empty "{}")
    2. By name+arguments - remove complete duplicates
    
    Args:
        tool_calls: List of tool calls
    
    Returns:
        List of unique tool calls
    """
    # First deduplicate by id - keep tool call with non-empty arguments
    by_id: Dict[str, Dict[str, Any]] = {}
    for tc in tool_calls:
        tc_id = tc.get("id", "")
        if not tc_id:
            # Without id - add as is (will be deduplicated by name+args)
            continue
        
        existing = by_id.get(tc_id)
        if existing is None:
            by_id[tc_id] = tc
        else:
            # Duplicate by id exists - keep the one with more arguments
            existing_args = existing.get("function", {}).get("arguments", "{}")
            current_args = tc.get("function", {}).get("arguments", "{}")
            
            # Prefer non-empty arguments
            if current_args != "{}" and (existing_args == "{}" or len(current_args) > len(existing_args)):
                logger.debug(f"Replacing tool call {tc_id} with better arguments: {len(existing_args)} -> {len(current_args)}")
                by_id[tc_id] = tc
    
    # Collect tool calls: first those with id, then without id
    result_with_id = list(by_id.values())
    result_without_id = [tc for tc in tool_calls if not tc.get("id")]
    
    # Now deduplicate by name+arguments for all
    seen = set()
    unique = []
    
    for tc in result_with_id + result_without_id:
        # Protection against None in function
        func = tc.get("function") or {}
        func_name = func.get("name") or ""
        func_args = func.get("arguments") or "{}"
        key = f"{func_name}-{func_args}"
        if key not in seen:
            seen.add(key)
            unique.append(tc)
    
    if len(tool_calls) != len(unique):
        logger.debug(f"Deduplicated tool calls: {len(tool_calls)} -> {len(unique)}")
    
    return unique


# U+FFFD, what a decoder writes in place of bytes it can't read
REPLACEMENT_CHARACTER = "\ufffd"
# A byte that was not valid UTF-8 on its own, as the "surrogateescape" handler keeps it
ESCAPED_BYTE_PATTERN = re.compile("[\udc80-\udcff]")
# Any other lone surrogate: it stands for no byte and can't be encoded
LONE_SURROGATE_PATTERN = re.compile("[\ud800-\udc7f\udd00-\udfff]")


def make_encodable(text: str) -> str:
    """
    Replaces what can't be encoded as UTF-8 with U+FFFD.

    For whole values (names, ids, signatures) and log messages. Deltas go through
    SplitCharacterJoiner instead, which can still put their bytes together.

    Args:
        text: Text decoded with the "surrogateescape" handler

    Returns:
        Text that is safe to send and to log
    """
    text = LONE_SURROGATE_PATTERN.sub(REPLACEMENT_CHARACTER, text)
    return text.encode("utf-8", "surrogateescape").decode("utf-8", "replace")


class SplitCharacterJoiner:
    """
    Puts together characters whose bytes are split between the deltas of one kind.

    A multi-byte character can begin in one frame and end in the next. Decoded frame
    by frame, each part turns into U+FFFD. Decoded with "surrogateescape", a part
    keeps its bytes, and this class holds them back until the rest arrives.

    The log tells where damage comes from: a join is reported at INFO, U+FFFD that was
    already in Kiro's text and bytes that could not be joined at WARNING, each once.

    Attributes:
        kind: What the deltas are, for the log ("content", "reasoning", "tool input")
    """

    def __init__(self, kind: str) -> None:
        """
        Initializes the joiner.

        Args:
            kind: What the deltas are, for the log
        """
        self.kind = kind
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._pending = False
        self._reported: Set[str] = set()

    def join(self, delta: str) -> str:
        """
        Returns the text that is complete after this delta.

        Args:
            delta: Delta decoded with the "surrogateescape" handler

        Returns:
            Encodable text, empty while a character waits for the rest of its bytes
        """
        if not delta:
            return ""
        if REPLACEMENT_CHARACTER in delta:
            self._report_once(
                "upstream",
                f"Kiro sent U+FFFD in {self.kind}: either the model wrote it, or the text "
                f"was damaged before it reached the gateway.",
            )
        delta = LONE_SURROGATE_PATTERN.sub(REPLACEMENT_CHARACTER, delta)
        if not self._pending and not ESCAPED_BYTE_PATTERN.search(delta):
            return delta

        was_pending = self._pending
        text = self._decoder.decode(delta.encode("utf-8", "surrogateescape"))
        self._pending = bool(self._decoder.getstate()[0])

        if text.count(REPLACEMENT_CHARACTER) > delta.count(REPLACEMENT_CHARACTER):
            self._report_lost()
        elif was_pending and text and "joined" not in self._reported:
            self._reported.add("joined")
            logger.info(f"Joined a character split between two Kiro frames in {self.kind}.")
        return text

    def flush(self) -> str:
        """
        Ends the run of deltas.

        Returns:
            U+FFFD if a character never got the rest of its bytes, otherwise ""
        """
        if not self._pending:
            return ""
        text = self._decoder.decode(b"", final=True)
        self._decoder.reset()
        self._pending = False
        self._report_lost()
        return text

    def _report_lost(self) -> None:
        """Reports bytes that don't form a character."""
        self._report_once(
            "lost",
            f"Bytes in {self.kind} from Kiro form no character and were replaced with U+FFFD.",
        )

    def _report_once(self, key: str, message: str) -> None:
        """
        Logs a warning the first time it happens.

        Args:
            key: What the warning is about
            message: Message without any of the response text
        """
        if key not in self._reported:
            self._reported.add(key)
            logger.warning(message)


class AwsEventStreamParser:
    """
    Parser for AWS Event Stream format.
    
    Kiro answers with a binary stream of frames. Each frame has headers - `:message-type`
    (event or exception), `:event-type` (assistantResponseEvent, toolUseEvent,
    reasoningContentEvent, metadataEvent, ...) - and a JSON payload.
    
    The parser reads frame by frame and dispatches on the event type. Nothing is dropped
    silently: a frame that reports a failure becomes an "exception" event, and an event
    type the gateway does not know is logged once.
    
    Input that is not framed (plain JSON objects one after another) is still accepted and
    scanned for known payload shapes, as before.

    Text, reasoning and tool input arrive as deltas. Every delta is passed on, one equal
    to the previous included, and a character split between two of them is joined. The
    caller ends the stream with finish().
    
    Events produced by feed():
    - content: Text content of response
    - reasoning: A piece of the model's own reasoning text
    - reasoning_signature: Signature that closes a reasoning block
    - stop: Why the model stopped ({"stop_reason": ..., "refusal": {...} | None})
    - usage: Credit consumption information
    - context_usage: Context usage percentage
    - exception: A failure Kiro reported inside the stream
    
    Tool calls (toolUseEvent frames) are accumulated and returned by get_tool_calls().
    
    Attributes:
        buffer: Buffer for accumulating unframed text
        current_tool_call: Current incomplete tool call
        tool_calls: List of completed tool calls
    
    Example:
        >>> parser = AwsEventStreamParser()
        >>> events = parser.feed(chunk)
        >>> for event in events:
        ...     if event["type"] == "content":
        ...         print(event["data"])
    """
    
    # Patterns for finding JSON events
    EVENT_PATTERNS = [
        ('{"content":', 'content'),
        ('{"name":', 'tool_start'),
        ('{"input":', 'tool_input'),
        ('{"stop":', 'tool_stop'),
        ('{"followupPrompt":', 'followup'),
        ('{"usage":', 'usage'),
        ('{"contextUsagePercentage":', 'context_usage'),
    ]
    # Payloads that carry deltas, where a character may be split between frames
    DELTA_PAYLOAD_PREFIXES = ('{"content":', '{"name":', '{"input":')
    
    def __init__(self):
        """Initializes the parser."""
        self.buffer = ""
        self._start_decoding()
        self.current_tool_call: Optional[Dict[str, Any]] = None
        self.tool_calls: List[Dict[str, Any]] = []
        
        # Framed input: bytes not yet forming a whole frame, and whether the input is
        # framed at all (None until enough bytes arrived to tell)
        self._frame_buffer: bytes = b""
        self._framed: Optional[bool] = None
        self._unhandled_event_types: Set[str] = set()
    
    def _start_decoding(self) -> None:
        """Creates the decoding state of a new stream."""
        self._text_decoder = codecs.getincrementaldecoder("utf-8")(errors="surrogateescape")
        self._content_joiner = SplitCharacterJoiner("content")
        self._reasoning_joiner = SplitCharacterJoiner("reasoning")
        self._tool_input_joiner = SplitCharacterJoiner("tool input")

    def finish(self) -> List[Dict[str, Any]]:
        """
        Ends the stream.

        Tool input is completed by get_tool_calls(), as before.

        Returns:
            Events for characters that were still waiting for the rest of their bytes
        """
        events: List[Dict[str, Any]] = []
        for event_type, joiner in (("reasoning", self._reasoning_joiner), ("content", self._content_joiner)):
            tail = joiner.flush()
            if tail:
                events.append({"type": event_type, "data": tail})
        return events

    def feed(self, chunk: bytes) -> List[Dict[str, Any]]:
        """
        Adds chunk to buffer and returns parsed events.
        
        Args:
            chunk: Bytes of data from stream
        
        Returns:
            List of events in {"type": str, "data": Any} format
        """
        if self._framed is None:
            self._frame_buffer += chunk
            self._framed = self._detect_framing(self._frame_buffer)
            if self._framed is None:
                return []  # not enough bytes to tell yet
            if not self._framed:
                pending, self._frame_buffer = self._frame_buffer, b""
                return self._feed_text(pending)
            return self._feed_frames()
        
        if self._framed:
            self._frame_buffer += chunk
            return self._feed_frames()
        
        return self._feed_text(chunk)
    
    @staticmethod
    def _read_prelude(data: bytes) -> Optional[Tuple[int, int]]:
        """
        Reads and checks the 12-byte prelude of a frame.
        
        Args:
            data: Bytes starting at a frame boundary (at least 12 of them)
        
        Returns:
            (total frame length, headers length), or None if this is not a valid prelude
        """
        total_length, headers_length, prelude_crc = struct.unpack_from(">III", data)
        if not EVENT_STREAM_MIN_FRAME_LENGTH <= total_length <= EVENT_STREAM_MAX_FRAME_LENGTH:
            return None
        if headers_length > total_length - EVENT_STREAM_MIN_FRAME_LENGTH:
            return None
        if zlib.crc32(data[:8]) != prelude_crc:
            return None
        return total_length, headers_length
    
    def _detect_framing(self, data: bytes) -> Optional[bool]:
        """
        Tells whether the input is a framed AWS event stream.
        
        Args:
            data: Everything received so far
        
        Returns:
            True for framed input, False for plain text, None if more bytes are needed
        """
        if not data:
            return None
        # Every frame is shorter than 16 MB, so its length starts with a zero byte.
        # JSON text never starts with one.
        if data[0] != 0:
            return False
        if len(data) < EVENT_STREAM_PRELUDE_LENGTH:
            return None
        return self._read_prelude(data) is not None
    
    @staticmethod
    def _parse_frame_headers(header_bytes: bytes) -> Dict[str, str]:
        """
        Parses the headers of a frame.
        
        Each header is: name length (1 byte), name, value type (1 byte), and for string
        values a 2-byte length followed by the value. Parsing stops at the first value that
        is not a string - Kiro sends none, and their lengths differ by type.
        
        Args:
            header_bytes: Header section of a frame
        
        Returns:
            Header names mapped to their string values
        """
        headers: Dict[str, str] = {}
        position = 0
        try:
            while position < len(header_bytes):
                name_length = header_bytes[position]
                position += 1
                name = header_bytes[position:position + name_length].decode("utf-8", errors="replace")
                position += name_length
                value_type = header_bytes[position]
                position += 1
                if value_type != EVENT_STREAM_HEADER_TYPE_STRING:
                    break
                (value_length,) = struct.unpack_from(">H", header_bytes, position)
                position += 2
                headers[name] = header_bytes[position:position + value_length].decode("utf-8", errors="replace")
                position += value_length
        except (IndexError, struct.error) as error:
            logger.warning(f"Malformed headers in Kiro response frame: {error}")
        return headers
    
    def _feed_frames(self) -> List[Dict[str, Any]]:
        """
        Extracts every complete frame from the frame buffer and returns its events.
        
        Returns:
            List of events in {"type": str, "data": Any} format
        """
        events: List[Dict[str, Any]] = []
        
        while len(self._frame_buffer) >= EVENT_STREAM_PRELUDE_LENGTH:
            prelude = self._read_prelude(self._frame_buffer)
            if prelude is None:
                # Lost the frame boundary. Carry on with the text scanner rather than
                # throw the rest of the answer away.
                logger.warning(
                    "Kiro response stopped being a valid event stream; "
                    "scanning the rest for known payloads."
                )
                self._framed = False
                pending, self._frame_buffer = self._frame_buffer, b""
                events.extend(self._feed_text(pending))
                return events
            
            total_length, headers_length = prelude
            if len(self._frame_buffer) < total_length:
                break  # frame not complete yet
            
            frame = self._frame_buffer[:total_length]
            self._frame_buffer = self._frame_buffer[total_length:]
            
            headers_end = EVENT_STREAM_PRELUDE_LENGTH + headers_length
            headers = self._parse_frame_headers(frame[EVENT_STREAM_PRELUDE_LENGTH:headers_end])
            payload = frame[headers_end:total_length - EVENT_STREAM_MESSAGE_CRC_LENGTH]
            events.extend(self._process_frame(headers, payload))
        
        return events
    
    def _process_frame(self, headers: Dict[str, str], payload: bytes) -> List[Dict[str, Any]]:
        """
        Converts one frame into events.
        
        Args:
            headers: Frame headers
            payload: Frame payload (JSON)
        
        Returns:
            Events produced by the frame (usually zero or one)
        """
        message_type = headers.get(":message-type", "event")
        payload_text = payload.decode("utf-8", errors="replace")
        
        if message_type in EVENT_STREAM_FAILURE_MESSAGE_TYPES:
            failure_type = headers.get(":exception-type") or headers.get(":error-code") or "unknown"
            message = headers.get(":error-message", "")
            try:
                data = json.loads(payload_text) if payload_text else {}
                if isinstance(data, dict):
                    message = data.get("message") or data.get("Message") or message
            except json.JSONDecodeError:
                message = message or payload_text
            return [{"type": "exception", "data": {"exception_type": failure_type, "message": message or payload_text}}]
        
        event_type = headers.get(":event-type", "")
        if event_type == EVENT_TYPE_REASONING or payload_text.startswith(self.DELTA_PAYLOAD_PREFIXES):
            # Keep the bytes of a split character for the joiner
            payload_text = payload.decode("utf-8", errors="surrogateescape")
        
        try:
            data = json.loads(payload_text) if payload_text else {}
        except json.JSONDecodeError:
            logger.warning(f"Failed to parse JSON in Kiro '{event_type}' frame: {make_encodable(payload_text[:100])}")
            return []
        
        if not isinstance(data, dict):
            return []
        
        if event_type == EVENT_TYPE_REASONING:
            events: List[Dict[str, Any]] = []
            if isinstance(data.get("text"), str) and data["text"]:
                text = self._reasoning_joiner.join(data["text"])
                if text:
                    events.append({"type": "reasoning", "data": text})
            if isinstance(data.get("signature"), str) and data["signature"]:
                events.append({"type": "reasoning_signature", "data": make_encodable(data["signature"])})
            return events
        
        if event_type == EVENT_TYPE_METADATA:
            return [self._process_metadata_event(data)]
        
        if event_type == EVENT_TYPE_METERING:
            return [{"type": "usage", "data": data.get("usage", 0)}]
        
        # Everything else is recognised by the shape of its payload, exactly as for
        # unframed input - text, tool calls, context usage.
        for pattern, legacy_type in self.EVENT_PATTERNS:
            if payload_text.startswith(pattern):
                event = self._process_event(data, legacy_type)
                return [event] if event else []
        
        if event_type not in self._unhandled_event_types:
            self._unhandled_event_types.add(event_type)
            logger.warning(
                f"Kiro sent an event the gateway does not handle: type='{event_type}', "
                f"fields={sorted(data.keys())}. It is ignored; if responses look incomplete, "
                f"this is the place to look."
            )
        return []
    
    @staticmethod
    def _process_metadata_event(data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Converts a metadataEvent payload into a "stop" event.
        
        Kiro reports why the model stopped here: END_TURN, TOOL_USE, MAX_TOKENS,
        CONTENT_FILTERED. When the request was declined, `stopDetails.refusal` carries the
        category and an explanation for the user.
        
        Args:
            data: Payload of the metadataEvent frame
        
        Returns:
            Event {"type": "stop", "data": {"stop_reason": str | None, "refusal": dict | None}}
        """
        refusal: Optional[Dict[str, str]] = None
        stop_details = data.get("stopDetails")
        if isinstance(stop_details, dict) and isinstance(stop_details.get("refusal"), dict):
            raw_refusal = stop_details["refusal"]
            refusal = {
                "category": str(raw_refusal.get("category") or ""),
                "explanation": str(raw_refusal.get("explanation") or ""),
            }
        
        stop_reason = data.get("stopReason")
        return {
            "type": "stop",
            "data": {
                "stop_reason": stop_reason if isinstance(stop_reason, str) else None,
                "refusal": refusal,
            },
        }
    
    def _feed_text(self, chunk: bytes) -> List[Dict[str, Any]]:
        """
        Scans unframed input for known JSON payloads.
        
        Args:
            chunk: Bytes of data from stream
        
        Returns:
            List of events in {"type": str, "data": Any} format
        """
        # A network chunk can end inside a character: the decoder keeps those bytes
        self.buffer += self._text_decoder.decode(chunk)
        
        events = []
        
        while True:
            # Find nearest pattern
            earliest_pos = -1
            earliest_type = None
            
            for pattern, event_type in self.EVENT_PATTERNS:
                pos = self.buffer.find(pattern)
                if pos != -1 and (earliest_pos == -1 or pos < earliest_pos):
                    earliest_pos = pos
                    earliest_type = event_type
            
            if earliest_pos == -1:
                break
            
            # Find JSON end
            json_end = find_matching_brace(self.buffer, earliest_pos)
            if json_end == -1:
                # JSON not complete, wait for more data
                break
            
            json_str = self.buffer[earliest_pos:json_end + 1]
            self.buffer = self.buffer[json_end + 1:]
            
            try:
                data = json.loads(json_str)
                event = self._process_event(data, earliest_type)
                if event:
                    events.append(event)
            except json.JSONDecodeError:
                logger.warning(f"Failed to parse JSON: {make_encodable(json_str[:100])}")
        
        return events
    
    def _process_event(self, data: dict, event_type: str) -> Optional[Dict[str, Any]]:
        """
        Processes a parsed event.
        
        Args:
            data: Parsed JSON
            event_type: Event type
        
        Returns:
            Processed event or None
        """
        if event_type == 'content':
            return self._process_content_event(data)
        elif event_type == 'tool_start':
            return self._process_tool_start_event(data)
        elif event_type == 'tool_input':
            return self._process_tool_input_event(data)
        elif event_type == 'tool_stop':
            return self._process_tool_stop_event(data)
        elif event_type == 'usage':
            return {"type": "usage", "data": data.get('usage', 0)}
        elif event_type == 'context_usage':
            return {"type": "context_usage", "data": data.get('contextUsagePercentage', 0)}
        
        return None
    
    def _process_content_event(self, data: dict) -> Optional[Dict[str, Any]]:
        """Processes content event."""
        content = data.get('content', '')
        
        # Skip followupPrompt
        if data.get('followupPrompt'):
            return None
        
        # Every event is a delta. One equal to the previous is the model repeating itself
        # ("10" + "0"), not a duplicate, so none is dropped
        if content:
            content = self._content_joiner.join(content)
            if not content:
                return None
        
        return {"type": "content", "data": content}
    
    def _process_tool_start_event(self, data: dict) -> Optional[Dict[str, Any]]:
        """Processes tool call start."""
        # Finalize previous tool call if exists
        if self.current_tool_call:
            self._finalize_tool_call()
        
        input_str = self._read_tool_input(data.get('input', ''))
        tool_id = data.get('toolUseId', generate_tool_call_id())
        tool_name = data.get('name', '')
        
        self.current_tool_call = {
            "id": make_encodable(tool_id) if isinstance(tool_id, str) else tool_id,
            "type": "function",
            "function": {
                "name": make_encodable(tool_name) if isinstance(tool_name, str) else tool_name,
                "arguments": input_str
            }
        }
        
        if data.get('stop'):
            self._finalize_tool_call()
        
        return None
    
    def _process_tool_input_event(self, data: dict) -> Optional[Dict[str, Any]]:
        """Processes input continuation for tool call."""
        if self.current_tool_call:
            input_str = self._read_tool_input(data.get('input', ''))
            self.current_tool_call['function']['arguments'] += input_str
        return None
    
    def _read_tool_input(self, input_data: Any) -> str:
        """
        Converts the `input` field of a tool event into argument text.

        Args:
            input_data: A fragment of JSON text, or a whole object

        Returns:
            Encodable text to append to the arguments
        """
        if isinstance(input_data, dict):
            # An empty object means that fragments will follow
            if not input_data:
                return ''
            # A whole object can't be half of a character, so nothing waits for more bytes
            return make_encodable(json.dumps(input_data, ensure_ascii=False))
        if not input_data:
            return ''
        return self._tool_input_joiner.join(str(input_data))

    def _process_tool_stop_event(self, data: dict) -> Optional[Dict[str, Any]]:
        """Processes tool call end."""
        if self.current_tool_call and data.get('stop'):
            self._finalize_tool_call()
        return None
    
    def _finalize_tool_call(self) -> None:
        """Finalizes current tool call and adds to list."""
        if not self.current_tool_call:
            return
        
        # A character the call never completed must not leak into the next call
        tail = self._tool_input_joiner.flush()
        if tail:
            self.current_tool_call['function']['arguments'] += tail

        # Try to parse and normalize arguments as JSON
        args = self.current_tool_call['function']['arguments']
        tool_name = self.current_tool_call['function'].get('name', 'unknown')
        
        logger.debug(f"Finalizing tool call '{tool_name}' with raw arguments: {repr(args)[:200]}")
        
        if isinstance(args, str):
            if args.strip():
                try:
                    parsed = json.loads(args)
                    # Ensure result is a JSON string
                    self.current_tool_call['function']['arguments'] = json.dumps(parsed)
                    logger.debug(f"Tool '{tool_name}' arguments parsed successfully: {list(parsed.keys()) if isinstance(parsed, dict) else type(parsed)}")
                except json.JSONDecodeError as e:
                    # Analyze the failure to provide better diagnostics
                    truncation_info = self._diagnose_json_truncation(args)
                    
                    if truncation_info["is_truncated"]:
                        # Mark for recovery system
                        self.current_tool_call['_truncation_detected'] = True
                        self.current_tool_call['_truncation_info'] = truncation_info
                        
                        # Check if recovery is enabled
                        from kiro.config import TRUNCATION_RECOVERY
                        tool_id = self.current_tool_call.get('id', 'unknown')
                        
                        # Clear error message: this is Kiro API's fault, not ours
                        logger.error(
                            f"Tool call truncated by Kiro API: "
                            f"tool='{tool_name}', id={tool_id}, size={truncation_info['size_bytes']} bytes, "
                            f"reason={truncation_info['reason']}. "
                            f"This is a Kiro API limitation. "
                            f"{'Model will be notified automatically about truncation.' if TRUNCATION_RECOVERY else 'Set TRUNCATION_RECOVERY=true in .env to auto-notify model about truncation.'}"
                        )
                    else:
                        # Regular JSON parse error
                        logger.warning(f"Failed to parse tool '{tool_name}' arguments: {e}. Raw: {args[:200]}")
                    
                    self.current_tool_call['function']['arguments'] = "{}"
            else:
                # Empty string - use empty object
                # This is normal behavior for duplicate tool calls from Kiro
                logger.debug(f"Tool '{tool_name}' has empty arguments string (will be deduplicated)")
                self.current_tool_call['function']['arguments'] = "{}"
        elif isinstance(args, dict):
            # If already an object - serialize to string
            self.current_tool_call['function']['arguments'] = json.dumps(args)
            logger.debug(f"Tool '{tool_name}' arguments already dict with keys: {list(args.keys())}")
        else:
            # Unknown type - empty object
            logger.warning(f"Tool '{tool_name}' has unexpected arguments type: {type(args)}")
            self.current_tool_call['function']['arguments'] = "{}"
        
        self.tool_calls.append(self.current_tool_call)
        self.current_tool_call = None
    
    def _diagnose_json_truncation(self, json_str: str) -> Dict[str, Any]:
        """
        Analyzes a malformed JSON string to determine if it was truncated.
        
        This helps distinguish between upstream issues (Kiro API cutting off
        large tool call arguments) and actual malformed JSON from the model.
        
        Args:
            json_str: The raw JSON string that failed to parse
        
        Returns:
            Dictionary with diagnostic information:
            - is_truncated: True if the JSON appears to be cut off
            - reason: Human-readable explanation of why it's truncated
            - size_bytes: Size of the received data
        """
        size_bytes = len(json_str.encode('utf-8'))
        stripped = json_str.strip()
        
        # Check for obvious truncation signs
        if not stripped:
            return {"is_truncated": False, "reason": "empty string", "size_bytes": size_bytes}
        
        # Count braces and brackets (simplified, doesn't account for strings perfectly)
        open_braces = stripped.count('{')
        close_braces = stripped.count('}')
        open_brackets = stripped.count('[')
        close_brackets = stripped.count(']')
        
        # Check if JSON starts with { but doesn't end with }
        if stripped.startswith('{') and not stripped.endswith('}'):
            missing = open_braces - close_braces
            return {
                "is_truncated": True,
                "reason": f"missing {missing} closing brace(s)",
                "size_bytes": size_bytes
            }
        
        # Check if JSON starts with [ but doesn't end with ]
        if stripped.startswith('[') and not stripped.endswith(']'):
            missing = open_brackets - close_brackets
            return {
                "is_truncated": True,
                "reason": f"missing {missing} closing bracket(s)",
                "size_bytes": size_bytes
            }
        
        # Check for unbalanced braces/brackets
        if open_braces != close_braces:
            diff = open_braces - close_braces
            return {
                "is_truncated": True,
                "reason": f"unbalanced braces ({open_braces} open, {close_braces} close)",
                "size_bytes": size_bytes
            }
        
        if open_brackets != close_brackets:
            diff = open_brackets - close_brackets
            return {
                "is_truncated": True,
                "reason": f"unbalanced brackets ({open_brackets} open, {close_brackets} close)",
                "size_bytes": size_bytes
            }
        
        # Check for unclosed string (ends with backslash or inside quotes)
        # This is a heuristic - count unescaped quotes
        quote_count = 0
        i = 0
        while i < len(stripped):
            if stripped[i] == '\\' and i + 1 < len(stripped):
                i += 2  # Skip escaped character
                continue
            if stripped[i] == '"':
                quote_count += 1
            i += 1
        
        if quote_count % 2 != 0:
            return {
                "is_truncated": True,
                "reason": "unclosed string literal",
                "size_bytes": size_bytes
            }
        
        # Doesn't look truncated, probably just malformed
        return {"is_truncated": False, "reason": "malformed JSON", "size_bytes": size_bytes}
    
    def get_tool_calls(self) -> List[Dict[str, Any]]:
        """
        Returns all collected tool calls.
        
        Finalizes current tool call if not finished.
        Removes duplicates.
        
        Returns:
            List of unique tool calls
        """
        if self.current_tool_call:
            self._finalize_tool_call()
        return deduplicate_tool_calls(self.tool_calls)
    
    def reset(self) -> None:
        """Resets parser state."""
        self.buffer = ""
        self._start_decoding()
        self.current_tool_call = None
        self.tool_calls = []
        self._frame_buffer = b""
        self._framed = None