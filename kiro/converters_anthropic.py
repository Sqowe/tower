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
Converters for transforming Anthropic Messages API format to Kiro format.

This module is an adapter layer that converts Anthropic-specific formats
to the unified format used by converters_core.py.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from loguru import logger

from kiro.config import HIDDEN_MODELS
from kiro.model_resolver import get_model_id_for_kiro
from kiro.models_anthropic import (
    AnthropicMessagesRequest,
    AnthropicMessage,
    AnthropicTool,
)
from kiro.converters_core import (
    UnifiedMessage,
    UnifiedTool,
    ThinkingConfig,
    build_kiro_payload,
    extract_text_content,
    extract_images_from_content,
)
from kiro.reasoning import reasoning_from_anthropic


# ==================================================================================================
# System-role Messages Inside the Conversation
# ==================================================================================================

# Kinds of mid-conversation tool change blocks
TOOL_ADDITION = "tool_addition"
TOOL_REMOVAL = "tool_removal"


@dataclass
class ConversationDirectives:
    """
    What the system-role messages of a conversation say, separated from the conversation.

    Attributes:
        messages: The conversation with every system-role message resolved: instructions
            turned into user-turn text, everything else removed
        leading_system_text: Text of system messages that precede the first turn
            (belongs to the system prompt)
        efforts: Reasoning efforts set by effort-only system messages, in message order
        tool_changes: Tool changes as (kind, tool name) pairs, in message order
    """
    messages: List[AnthropicMessage] = field(default_factory=list)
    leading_system_text: str = ""
    efforts: List[str] = field(default_factory=list)
    tool_changes: List[Tuple[str, str]] = field(default_factory=list)


def _block_field(block: Any, name: str) -> Any:
    """
    Reads a field from a content block that may be a dict or a Pydantic model.

    Args:
        block: Content block
        name: Field name

    Returns:
        Field value or None
    """
    if isinstance(block, dict):
        return block.get(name)
    return getattr(block, name, None)


def format_system_reminder(text: str) -> str:
    """
    Wraps a mid-conversation system instruction for delivery inside a user turn.

    Kiro has no system role inside the conversation, so the instruction travels as text.
    The `<system-reminder>` wrapper is the form Anthropic documents for models without
    system-role support: it tells the model the text comes from the operator, not from
    the person typing.

    Args:
        text: Instruction text

    Returns:
        Wrapped text
    """
    return f"<system-reminder>\n{text}\n</system-reminder>"


def resolve_system_messages(messages: List[AnthropicMessage]) -> ConversationDirectives:
    """
    Resolves the system-role messages of an Anthropic conversation.

    The Anthropic API accepts system-role messages inside `messages` on newer models, and
    clients use them for three different things. Kiro has none of them, so each is mapped:

    - Reasoning effort (`output_config.effort`, usually with empty content): collected.
      It is a request setting, not part of the conversation.
    - Tool changes (`tool_addition` / `tool_removal` blocks): collected, and applied to
      the tool list by resolve_active_tools().
    - Instruction text: kept where it is in the conversation, as user-turn text wrapped
      by format_system_reminder(). The order of instructions is preserved - an update
      issued at turn 5 stays at turn 5. Text that precedes the first turn is part of the
      system prompt instead.

    Args:
        messages: Messages of the request

    Returns:
        ConversationDirectives with the resolved conversation and the collected settings
    """
    directives = ConversationDirectives()
    leading_parts: List[str] = []
    conversation_started = False

    for msg in messages:
        if msg.role != "system":
            conversation_started = True
            directives.messages.append(msg)
            continue

        output_config = msg.output_config
        if isinstance(output_config, dict) and output_config.get("effort") is not None:
            directives.efforts.append(output_config["effort"])

        if isinstance(msg.content, list):
            for block in msg.content:
                block_type = _block_field(block, "type")
                if block_type in (TOOL_ADDITION, TOOL_REMOVAL):
                    tool_ref = _block_field(block, "tool")
                    tool_name = tool_ref.get("name") if isinstance(tool_ref, dict) else None
                    if tool_name:
                        directives.tool_changes.append((block_type, tool_name))

        text = convert_anthropic_content_to_text(msg.content).strip()
        if not text:
            continue

        if conversation_started:
            directives.messages.append(
                AnthropicMessage(role="user", content=format_system_reminder(text))
            )
        else:
            leading_parts.append(text)

    directives.leading_system_text = "\n\n".join(leading_parts)

    system_count = len(messages) - len([m for m in messages if m.role != "system"])
    if system_count:
        logger.debug(
            f"Resolved {system_count} system-role message(s): "
            f"efforts={directives.efforts}, tool_changes={len(directives.tool_changes)}, "
            f"leading_text={len(directives.leading_system_text)} chars"
        )

    return directives


def _has_tool_search(tools: List[Any]) -> bool:
    """
    Tells whether a tool list contains a tool search tool.

    A tool search tool lets the model load deferred tools on its own, by searching for
    them (server-side `tool_search_tool_*`, or a client tool such as Claude Code's
    ToolSearch). The gateway cannot run a search, so with such a tool present every
    deferred tool stays visible.

    Args:
        tools: Tools of the request

    Returns:
        True if a tool search tool is declared
    """
    for tool in tools:
        tool_type = _block_field(tool, "type") or ""
        tool_name = _block_field(tool, "name") or ""
        normalized = f"{tool_type} {tool_name}".lower().replace("_", "").replace("-", "")
        if "toolsearch" in normalized:
            return True
    return False


def resolve_active_tools(
    tools: Optional[List[AnthropicTool]],
    tool_changes: List[Tuple[str, str]],
) -> Optional[List[AnthropicTool]]:
    """
    Works out which tools the model has at the end of the conversation.

    With mid-conversation tool changes the request declares every tool that ever
    existed, and the conversation says which of them are available. Kiro takes one
    tool list per request, so that list has to be the current state:

    - A tool withdrawn by `tool_removal` (and not added back later) is left out.
    - A deferred tool (`defer_loading: true`) is left out until a `tool_addition`
      names it - unless the request has a tool search tool, which could load any
      deferred tool; then all of them stay.
    - Every other tool stays.

    Args:
        tools: Tools declared in the request (or None)
        tool_changes: (kind, tool name) pairs from resolve_system_messages(), in order

    Returns:
        Tools available to the model, in their declared order (None if the request has none)
    """
    if not tools:
        return tools

    # The last change for a tool wins
    final_change: Dict[str, str] = {}
    for kind, tool_name in tool_changes:
        final_change[tool_name] = kind

    searchable = _has_tool_search(tools)
    active: List[AnthropicTool] = []
    hidden: List[str] = []

    for tool in tools:
        name = _block_field(tool, "name") or ""
        change = final_change.get(name)
        deferred = bool(_block_field(tool, "defer_loading"))

        if change == TOOL_REMOVAL:
            hidden.append(name)
        elif deferred and change != TOOL_ADDITION and not searchable:
            hidden.append(name)
        else:
            active.append(tool)

    if hidden:
        logger.debug(f"Tools not available at this point of the conversation: {hidden}")

    return active


def convert_anthropic_content_to_text(content: Any) -> str:
    """
    Extracts text content from Anthropic message content.

    Anthropic content can be:
    - String: "Hello, world!"
    - List of content blocks: [{"type": "text", "text": "Hello"}]

    Args:
        content: Anthropic message content

    Returns:
        Extracted text content
    """
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        text_parts = []
        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text":
                    text_parts.append(block.get("text", ""))
            elif hasattr(block, "type") and block.type == "text":
                text_parts.append(block.text)
        return "".join(text_parts)

    return str(content) if content else ""


def extract_system_prompt(system: Any) -> str:
    """
    Extracts system prompt text from Anthropic system field.

    Anthropic API supports system in two formats:
    1. String: "You are helpful"
    2. List of content blocks: [{"type": "text", "text": "...", "cache_control": {...}}]

    The second format is used for prompt caching with cache_control.
    We extract only the text, ignoring cache_control (not supported by Kiro).

    Args:
        system: System prompt in string or list format

    Returns:
        Extracted system prompt as string
    """
    if system is None:
        return ""

    if isinstance(system, str):
        return system

    if isinstance(system, list):
        text_parts = []
        for block in system:
            if isinstance(block, dict):
                # Handle {"type": "text", "text": "...", "cache_control": {...}}
                if block.get("type") == "text":
                    text_parts.append(block.get("text", ""))
            elif hasattr(block, "type") and block.type == "text":
                # Handle Pydantic model
                text_parts.append(getattr(block, "text", ""))
        return "\n".join(text_parts)

    return str(system)


def extract_tool_results_from_anthropic_content(content: Any) -> List[Dict[str, Any]]:
    """
    Extracts tool results from Anthropic message content.

    Looks for content blocks with type="tool_result".

    Args:
        content: Anthropic message content (list of content blocks)

    Returns:
        List of tool results in unified format
    """
    tool_results = []

    if not isinstance(content, list):
        return tool_results

    for block in content:
        block_type = None
        tool_use_id = None
        result_content = ""

        if isinstance(block, dict):
            block_type = block.get("type")
            tool_use_id = block.get("tool_use_id")
            result_content = block.get("content", "")
        elif hasattr(block, "type"):
            block_type = block.type
            tool_use_id = getattr(block, "tool_use_id", None)
            result_content = getattr(block, "content", "")

        if block_type == "tool_result" and tool_use_id:
            # Convert content to text if it's a list
            if isinstance(result_content, list):
                result_content = extract_text_content(result_content)
            elif not isinstance(result_content, str):
                result_content = str(result_content) if result_content else ""

            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": tool_use_id,
                    "content": result_content or "(empty result)",
                }
            )

    return tool_results


def extract_images_from_tool_results(content: Any) -> List[Dict[str, Any]]:
    """
    Extracts images from tool_result content blocks.

    Tool results in Anthropic format can contain images (e.g., screenshots from browser tools).
    This function extracts those images so they can be passed to the model.

    Args:
        content: Anthropic message content (list of content blocks)

    Returns:
        List of images in unified format: [{"media_type": "image/jpeg", "data": "base64..."}]
    """
    images: List[Dict[str, Any]] = []

    if not isinstance(content, list):
        return images

    for block in content:
        block_type = None
        result_content = None

        if isinstance(block, dict):
            block_type = block.get("type")
            result_content = block.get("content")
        elif hasattr(block, "type"):
            block_type = block.type
            result_content = getattr(block, "content", None)

        if block_type == "tool_result" and isinstance(result_content, list):
            # Extract images from the tool_result's content
            tool_result_images = extract_images_from_content(result_content)
            images.extend(tool_result_images)

    if images:
        logger.debug(f"Extracted {len(images)} image(s) from tool_result content")

    return images


def extract_tool_uses_from_anthropic_content(content: Any) -> List[Dict[str, Any]]:
    """
    Extracts tool uses from Anthropic assistant message content.

    Looks for content blocks with type="tool_use".

    Args:
        content: Anthropic message content (list of content blocks)

    Returns:
        List of tool calls in unified format
    """
    tool_calls = []

    if not isinstance(content, list):
        return tool_calls

    for block in content:
        block_type = None
        tool_id = None
        tool_name = None
        tool_input = {}

        if isinstance(block, dict):
            block_type = block.get("type")
            tool_id = block.get("id")
            tool_name = block.get("name")
            tool_input = block.get("input", {})
        elif hasattr(block, "type"):
            block_type = block.type
            tool_id = getattr(block, "id", None)
            tool_name = getattr(block, "name", None)
            tool_input = getattr(block, "input", {})

        if block_type == "tool_use" and tool_id and tool_name:
            tool_calls.append(
                {
                    "id": tool_id,
                    "type": "function",
                    "function": {
                        "name": tool_name,
                        "arguments": tool_input
                        if isinstance(tool_input, str)
                        else tool_input,
                    },
                }
            )

    return tool_calls


def convert_anthropic_messages(
    messages: List[AnthropicMessage],
) -> List[UnifiedMessage]:
    """
    Converts Anthropic messages to unified format.

    Handles:
    - Text content (string or list of text blocks)
    - Tool use blocks (assistant messages)
    - Tool result blocks (user messages)

    Args:
        messages: List of Anthropic messages

    Returns:
        List of messages in unified format
    """

    unified_messages = []
    total_tool_calls = 0
    total_tool_results = 0
    total_images = 0

    for msg in messages:
        role = msg.role
        content = msg.content

        # Extract text content
        text_content = convert_anthropic_content_to_text(content)

        # Extract tool-related data and images based on role
        tool_calls = None
        tool_results = None
        images = None

        if role == "assistant":
            # Assistant messages may contain tool_use blocks
            tool_calls = extract_tool_uses_from_anthropic_content(content)
            if tool_calls:
                total_tool_calls += len(tool_calls)

        elif role == "user":
            # User messages may contain tool_result blocks and images
            tool_results = extract_tool_results_from_anthropic_content(content)
            if tool_results:
                total_tool_results += len(tool_results)

            # Extract images from user messages (both top-level and inside tool_results)
            images = extract_images_from_content(content)

            # Also extract images from inside tool_result content blocks
            # (e.g., screenshots returned by browser MCP tools)
            tool_result_images = extract_images_from_tool_results(content)
            if tool_result_images:
                if images:
                    images.extend(tool_result_images)
                else:
                    images = tool_result_images

            if images:
                total_images += len(images)

        unified_msg = UnifiedMessage(
            role=role,
            content=text_content,
            tool_calls=tool_calls if tool_calls else None,
            tool_results=tool_results if tool_results else None,
            images=images if images else None,
        )
        unified_messages.append(unified_msg)

    # Log summary if any tool content or images were found
    if total_tool_calls > 0 or total_tool_results > 0 or total_images > 0:
        logger.debug(
            f"Converted {len(messages)} Anthropic messages: "
            f"{total_tool_calls} tool_calls, {total_tool_results} tool_results, {total_images} images"
        )

    return unified_messages


def convert_anthropic_tools(
    tools: Optional[List[AnthropicTool]],
) -> Optional[List[UnifiedTool]]:
    """
    Converts Anthropic tools to unified format.

    Args:
        tools: List of Anthropic tools

    Returns:
        List of tools in unified format, or None if no tools
    """
    if not tools:
        return None

    unified_tools = []
    for tool in tools:
        # Handle both dict and Pydantic model
        if isinstance(tool, dict):
            name = tool.get("name", "")
            description = tool.get("description")
            input_schema = tool.get("input_schema", {})
        else:
            name = tool.name
            description = tool.description
            input_schema = tool.input_schema

        unified_tools.append(
            UnifiedTool(name=name, description=description, input_schema=input_schema)
        )

    return unified_tools if unified_tools else None


def extract_thinking_config_from_anthropic(request: AnthropicMessagesRequest) -> ThinkingConfig:
    """
    Extract thinking configuration from Anthropic request.
    
    Handles thinking parameter:
    - {"type": "enabled", "budget_tokens": N} → enabled with budget
    - {"type": "disabled"} → disabled
    - None → enabled with default budget
    
    Args:
        request: Anthropic MessagesRequest
    
    Returns:
        ThinkingConfig for core layer
    
    Examples:
        >>> # No thinking specified → use defaults
        >>> request = AnthropicMessagesRequest(model="claude-sonnet-4.5", messages=[...], max_tokens=4096)
        >>> extract_thinking_config_from_anthropic(request)
        ThinkingConfig(enabled=True, budget_tokens=None)
        
        >>> # Explicitly disabled
        >>> request.thinking = {"type": "disabled"}
        >>> extract_thinking_config_from_anthropic(request)
        ThinkingConfig(enabled=False, budget_tokens=None)
        
        >>> # Enabled with custom budget
        >>> request.thinking = {"type": "enabled", "budget_tokens": 8000}
        >>> extract_thinking_config_from_anthropic(request)
        ThinkingConfig(enabled=True, budget_tokens=8000)
    """
    if not request.thinking:
        # No thinking specified → use defaults
        return ThinkingConfig(enabled=True, budget_tokens=None)
    
    if not isinstance(request.thinking, dict):
        # Invalid format → use defaults
        return ThinkingConfig(enabled=True, budget_tokens=None)
    
    thinking_type = request.thinking.get("type")
    
    if thinking_type == "disabled":
        # Explicitly disabled
        return ThinkingConfig(enabled=False, budget_tokens=None)
    
    if thinking_type == "enabled":
        # Extract budget_tokens
        budget = request.thinking.get("budget_tokens")
        if budget:
            logger.debug(f"Extracted thinking config from Anthropic: type='enabled', budget={budget}")
        return ThinkingConfig(enabled=True, budget_tokens=budget)
    
    # Unknown type → use defaults
    return ThinkingConfig(enabled=True, budget_tokens=None)


def anthropic_to_kiro(
    request: AnthropicMessagesRequest, conversation_id: str, profile_arn: str
) -> dict:
    """
    Converts Anthropic Messages API request to Kiro API payload.

    This is the main entry point for Anthropic → Kiro conversion.

    Key differences from OpenAI:
    - System prompt is a separate field (not in messages)
    - Content can be string or list of content blocks
    - Tool format uses input_schema instead of parameters

    Args:
        request: Anthropic MessagesRequest
        conversation_id: Unique conversation ID
        profile_arn: AWS CodeWhisperer profile ARN

    Returns:
        Payload dictionary for POST request to Kiro API

    Raises:
        ValueError: If there are no messages to send
    """
    # Resolve system-role messages inside the conversation: they carry instructions,
    # reasoning effort and tool changes, none of which Kiro has a place for in a turn
    directives = resolve_system_messages(request.messages)

    # Convert messages to unified format
    unified_messages = convert_anthropic_messages(directives.messages)

    # Convert the tools available at this point of the conversation to unified format
    unified_tools = convert_anthropic_tools(
        resolve_active_tools(request.tools, directives.tool_changes)
    )

    # System prompt is already separate in Anthropic format!
    # It can be a string or list of content blocks (for prompt caching)
    system_prompt = extract_system_prompt(request.system)
    if directives.leading_system_text:
        system_prompt = (
            f"{system_prompt}\n\n{directives.leading_system_text}"
            if system_prompt else directives.leading_system_text
        )

    # Get model ID for Kiro API (normalizes + resolves hidden models)
    # Pass-through principle: we normalize and send to Kiro, Kiro decides if valid
    model_id = get_model_id_for_kiro(request.model, HIDDEN_MODELS)

    # Extract fake reasoning configuration from thinking parameter
    thinking_config = extract_thinking_config_from_anthropic(request)

    # The same setting in Kiro's own vocabulary, for native reasoning
    reasoning = reasoning_from_anthropic(request.thinking, request.output_config, directives.efforts)

    logger.debug(
        f"Converting Anthropic request: model={request.model} -> {model_id}, "
        f"messages={len(unified_messages)}, tools={len(unified_tools) if unified_tools else 0}, "
        f"system_prompt_length={len(system_prompt)}, "
        f"thinking_enabled={thinking_config.enabled}, thinking_budget={thinking_config.budget_tokens}"
    )

    # Use core function to build payload
    result = build_kiro_payload(
        messages=unified_messages,
        system_prompt=system_prompt,
        model_id=model_id,
        tools=unified_tools,
        conversation_id=conversation_id,
        profile_arn=profile_arn,
        thinking_config=thinking_config,
        reasoning=reasoning,
    )

    return result.payload
