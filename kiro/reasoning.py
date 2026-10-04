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
Native reasoning support for Kiro Gateway.

Kiro controls a model's thinking through one top-level object of the
generateAssistantResponse request, the same one the Kiro IDE sends:

    "additionalModelRequestFields": {
        "thinking": {"type": "adaptive" | "disabled", "display": "summarized" | "omitted"},
        "output_config": {"effort": "low" | "medium" | "high" | "xhigh" | "max"}
    }

This module is the single place that knows about that object. It:

1. Translates what a client asked for (OpenAI `reasoning_effort`, Anthropic `thinking` /
   `output_config.effort` / effort-only system messages) into a `ReasoningRequest`.
2. Decides, per request, whether reasoning is handled natively or by fake reasoning
   (`plan_reasoning`).
3. Keeps what Kiro itself says about each model (`ReasoningCapabilities`). Kiro validates the
   object strictly and names the allowed values in its 400 answer, so the gateway learns the
   limits of a model from the first rejection instead of carrying a hardcoded table.
4. Resends a rejected request with the object corrected or removed
   (`send_with_reasoning_negotiation`), so an unsupported setting never fails the request.

See docs/en/REASONING.md for the full picture.
"""

import json
import re
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import httpx
from loguru import logger

from kiro.config import (
    NATIVE_REASONING_DISPLAY,
    NATIVE_REASONING_ENABLED,
    NATIVE_REASONING_MODELS,
)


# ==================================================================================================
# Constants
# ==================================================================================================

# Name of the Kiro request field that carries the thinking settings.
ADDITIONAL_FIELDS_KEY = "additionalModelRequestFields"

# Effort levels Kiro knows, from least to most thinking. Individual models accept a subset.
KIRO_EFFORT_LEVELS: Tuple[str, ...] = ("low", "medium", "high", "xhigh", "max")

THINKING_ADAPTIVE = "adaptive"
THINKING_DISABLED = "disabled"
THINKING_TYPES: Tuple[str, ...] = (THINKING_ADAPTIVE, THINKING_DISABLED)

DISPLAY_SUMMARIZED = "summarized"
DISPLAY_OMITTED = "omitted"
DISPLAY_VALUES: Tuple[str, ...] = (DISPLAY_SUMMARIZED, DISPLAY_OMITTED)

# Client effort names that Kiro does not have, mapped to the nearest Kiro level.
# "minimal" -> "low" is the same choice the pi SDK makes for adaptive-thinking models.
_EFFORT_ALIASES: Dict[str, str] = {"minimal": "low"}

# Client effort names that mean "do not think".
_DISABLED_EFFORTS: Set[str] = {"none", "off", "disabled"}

# Anthropic `thinking.type` values that mean "think". "enabled" is the budget-based form of
# older models; Kiro has no token budget, so it becomes plain adaptive thinking.
_THINKING_ON_TYPES: Set[str] = {"adaptive", "enabled"}

# How many times a rejected request is corrected and resent before native reasoning is
# dropped for that request. Each rejection names one problem, and the object has three
# independent values (thinking type, display, effort), so three rounds cover the worst case.
MAX_NEGOTIATION_ROUNDS = 3

_ENUMERATION_RE = re.compile(r"enumeration \[(.*?)\]", re.DOTALL)
_ENUM_VALUE_RE = re.compile(r'"([^"]*)"')
_UNDEFINED_PROPERTY_RE = re.compile(r"property '([^']+)' is not defined")


# ==================================================================================================
# What the client asked for
# ==================================================================================================

@dataclass
class ReasoningRequest:
    """
    A client's reasoning setting, expressed in Kiro's vocabulary.

    Every field is None when the client said nothing about it; the gateway then sends
    nothing and the model behaves as Kiro configures it by default.

    Attributes:
        thinking: "adaptive" (think), "disabled" (do not think) or None
        effort: One of KIRO_EFFORT_LEVELS or None
        display: "summarized" (return readable reasoning), "omitted" or None
    """
    thinking: Optional[str] = None
    effort: Optional[str] = None
    display: Optional[str] = None

    @property
    def is_specified(self) -> bool:
        """Whether the client asked for anything at all."""
        return self.thinking is not None or self.effort is not None


def normalize_effort(value: Any) -> Optional[str]:
    """
    Converts a client effort name to a Kiro effort level.

    Args:
        value: Effort as sent by the client ("minimal", "low", ..., "max")

    Returns:
        A Kiro effort level, or None when the value is missing, means "off",
        or is not an effort name at all

    Examples:
        >>> normalize_effort("minimal")
        'low'
        >>> normalize_effort("XHigh")
        'xhigh'
        >>> normalize_effort("none") is None
        True
    """
    if not isinstance(value, str):
        return None

    effort = value.strip().lower()
    if not effort or effort in _DISABLED_EFFORTS:
        return None

    effort = _EFFORT_ALIASES.get(effort, effort)
    if effort not in KIRO_EFFORT_LEVELS:
        logger.warning(
            f"Unknown reasoning effort '{value}' ignored. "
            f"Supported: minimal, {', '.join(KIRO_EFFORT_LEVELS)}."
        )
        return None

    return effort


def reasoning_from_openai(reasoning_effort: Optional[str]) -> ReasoningRequest:
    """
    Builds a ReasoningRequest from the OpenAI `reasoning_effort` parameter.

    Args:
        reasoning_effort: Value of `reasoning_effort`, or None when the client omitted it

    Returns:
        ReasoningRequest; unspecified when the parameter is absent or unknown

    Examples:
        >>> reasoning_from_openai("none")
        ReasoningRequest(thinking='disabled', effort=None, display=None)
        >>> reasoning_from_openai("minimal")
        ReasoningRequest(thinking='adaptive', effort='low', display=None)
        >>> reasoning_from_openai(None)
        ReasoningRequest(thinking=None, effort=None, display=None)
    """
    if not isinstance(reasoning_effort, str) or not reasoning_effort.strip():
        return ReasoningRequest()

    if reasoning_effort.strip().lower() in _DISABLED_EFFORTS:
        return ReasoningRequest(thinking=THINKING_DISABLED)

    effort = normalize_effort(reasoning_effort)
    if effort is None:
        return ReasoningRequest()

    return ReasoningRequest(thinking=THINKING_ADAPTIVE, effort=effort)


def reasoning_from_anthropic(
    thinking: Any,
    output_config: Any,
    message_efforts: Sequence[Any] = (),
) -> ReasoningRequest:
    """
    Builds a ReasoningRequest from the Anthropic request parameters.

    Three places can carry the setting, and all of them are used by real clients:

    - top-level `thinking`: {"type": "adaptive" | "enabled" | "disabled", "display": ...}
    - top-level `output_config`: {"effort": ...}
    - effort-only system messages inside `messages`
      ({"role": "system", "content": [], "output_config": {"effort": ...}}). Each one changes
      the effort from that point on, so the last one is the effort of the answer being
      generated and it wins over the top-level value.

    A token budget (`thinking.budget_tokens`) cannot be passed on: Kiro has no budget control.
    Budget-based thinking therefore becomes adaptive thinking at the model's own effort.

    Args:
        thinking: Top-level `thinking` parameter (dict) or None
        output_config: Top-level `output_config` parameter (dict) or None
        message_efforts: Efforts found in effort-only system messages, in message order

    Returns:
        ReasoningRequest; unspecified when the client set none of the three

    Examples:
        >>> reasoning_from_anthropic({"type": "disabled"}, None)
        ReasoningRequest(thinking='disabled', effort=None, display=None)
        >>> reasoning_from_anthropic({"type": "adaptive"}, {"effort": "high"}, ["max"])
        ReasoningRequest(thinking='adaptive', effort='max', display=None)
    """
    thinking_type: Optional[str] = None
    display: Optional[str] = None

    if isinstance(thinking, dict):
        raw_type = thinking.get("type")
        if raw_type == THINKING_DISABLED:
            thinking_type = THINKING_DISABLED
        elif raw_type in _THINKING_ON_TYPES:
            thinking_type = THINKING_ADAPTIVE

        raw_display = thinking.get("display")
        if raw_display in DISPLAY_VALUES:
            display = raw_display

    effort: Optional[str] = None
    for candidate in reversed(list(message_efforts)):
        effort = normalize_effort(candidate)
        if effort is not None:
            break

    if effort is None and isinstance(output_config, dict):
        effort = normalize_effort(output_config.get("effort"))

    # An effort level without an explicit thinking type means "think at this level":
    # on some models (Sonnet 5) an effort alone does not switch thinking on.
    if thinking_type is None and effort is not None:
        thinking_type = THINKING_ADAPTIVE

    return ReasoningRequest(thinking=thinking_type, effort=effort, display=display)


def clamp_effort(effort: str, allowed: Sequence[str]) -> Optional[str]:
    """
    Fits an effort level into the levels a model accepts.

    The gateway never asks for more than the client did: it picks the highest allowed
    level that is not above the requested one. Only when every allowed level is above
    the request does it pick the lowest allowed one.

    Args:
        effort: Requested Kiro effort level
        allowed: Levels the model accepts

    Returns:
        The level to send, or None when the model accepts no known level

    Examples:
        >>> clamp_effort("xhigh", ["low", "medium", "high", "max"])
        'high'
        >>> clamp_effort("low", ["medium", "high"])
        'medium'
    """
    known_allowed = [level for level in KIRO_EFFORT_LEVELS if level in allowed]
    if not known_allowed:
        return None
    if effort in known_allowed:
        return effort
    if effort not in KIRO_EFFORT_LEVELS:
        return None

    requested_rank = KIRO_EFFORT_LEVELS.index(effort)
    not_above = [level for level in known_allowed if KIRO_EFFORT_LEVELS.index(level) <= requested_rank]
    return not_above[-1] if not_above else known_allowed[0]


# ==================================================================================================
# What Kiro says about each model
# ==================================================================================================

@dataclass
class ModelReasoningSupport:
    """
    What is known about one model's native reasoning settings.

    Attributes:
        supported: True - accepts the settings; False - rejects them; None - not known yet
        efforts: Effort levels the model accepts, once Kiro has named them
        thinking_types: Thinking types the model accepts, once Kiro has named them
        displays: Display values the model accepts, once Kiro has named them
        rejected_properties: Top-level properties ("thinking", "output_config") the model's
            schema does not define
    """
    supported: Optional[bool] = None
    efforts: Optional[Tuple[str, ...]] = None
    thinking_types: Optional[Tuple[str, ...]] = None
    displays: Optional[Tuple[str, ...]] = None
    rejected_properties: Set[str] = field(default_factory=set)


class ReasoningCapabilities:
    """
    Per-model knowledge about native reasoning, learned from Kiro's answers.

    Starts from a list of models known to accept the settings and is corrected at run time:
    a successful request with the settings marks the model as supported, a rejection marks
    it as unsupported or records the values Kiro allows.

    The knowledge lives for the lifetime of the process. It is not persisted: relearning
    costs one fast rejected request per model.

    Example:
        >>> capabilities = ReasoningCapabilities(["claude-opus-5"])
        >>> capabilities.is_supported("claude-opus-5")
        True
        >>> capabilities.is_supported("some-new-model") is None
        True
    """

    def __init__(self, known_models: Iterable[str] = ()) -> None:
        """
        Initializes the registry.

        Args:
            known_models: Kiro model ids known to accept native reasoning settings
        """
        self._models: Dict[str, ModelReasoningSupport] = {}
        self.reset(known_models)

    def reset(self, known_models: Iterable[str] = ()) -> None:
        """
        Forgets everything learned and starts again from the given list.

        Args:
            known_models: Kiro model ids known to accept native reasoning settings
        """
        self._models = {model_id: ModelReasoningSupport(supported=True) for model_id in known_models}

    def get(self, model_id: str) -> ModelReasoningSupport:
        """
        Returns what is known about a model, creating an empty record if needed.

        Args:
            model_id: Kiro model id

        Returns:
            The model's support record (shared, mutable)
        """
        if model_id not in self._models:
            self._models[model_id] = ModelReasoningSupport()
        return self._models[model_id]

    def is_supported(self, model_id: str) -> Optional[bool]:
        """
        Tells whether a model accepts native reasoning settings.

        Args:
            model_id: Kiro model id

        Returns:
            True, False, or None when not known yet
        """
        record = self._models.get(model_id)
        return record.supported if record else None

    def mark_supported(self, model_id: str) -> None:
        """
        Records that Kiro accepted native reasoning settings for a model.

        Args:
            model_id: Kiro model id
        """
        record = self.get(model_id)
        if record.supported is not True:
            logger.info(f"Native reasoning: '{model_id}' accepts reasoning settings.")
        record.supported = True

    def mark_unsupported(self, model_id: str) -> None:
        """
        Records that Kiro rejects native reasoning settings for a model.

        Args:
            model_id: Kiro model id
        """
        record = self.get(model_id)
        if record.supported is not False:
            logger.info(
                f"Native reasoning: '{model_id}' does not accept reasoning settings. "
                f"They will not be sent to this model again."
            )
        record.supported = False


# Process-wide registry, seeded from configuration.
reasoning_capabilities = ReasoningCapabilities(NATIVE_REASONING_MODELS)


# ==================================================================================================
# Building the Kiro object
# ==================================================================================================

def build_additional_model_request_fields(
    request: ReasoningRequest,
    support: ModelReasoningSupport,
    default_display: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    Builds the `additionalModelRequestFields` object for a request.

    Applies everything already known about the model, so a value Kiro has rejected once
    is not sent twice. Only keys Kiro's schema defines are produced: any other key inside
    `thinking` makes Kiro answer with a bare "Improperly formed request".

    Args:
        request: What the client asked for
        support: What is known about the model
        default_display: Display to request when the client did not choose one
            (defaults to the NATIVE_REASONING_DISPLAY setting)

    Returns:
        The object to send, or None when there is nothing to send

    Examples:
        >>> build_additional_model_request_fields(
        ...     ReasoningRequest(thinking="adaptive", effort="high"), ModelReasoningSupport())
        {'thinking': {'type': 'adaptive', 'display': 'summarized'}, 'output_config': {'effort': 'high'}}
        >>> build_additional_model_request_fields(
        ...     ReasoningRequest(thinking="disabled"), ModelReasoningSupport())
        {'thinking': {'type': 'disabled'}}
    """
    if not request.is_specified:
        return None

    fields: Dict[str, Any] = {}

    thinking_type = request.thinking
    if thinking_type is None and request.effort is not None:
        thinking_type = THINKING_ADAPTIVE

    if thinking_type is not None and "thinking" not in support.rejected_properties:
        if support.thinking_types is not None and thinking_type not in support.thinking_types:
            # The model cannot be put into this mode; leave the choice to the model.
            thinking_type = None

        if thinking_type is not None:
            thinking: Dict[str, Any] = {"type": thinking_type}
            if thinking_type == THINKING_ADAPTIVE:
                display = request.display or default_display or NATIVE_REASONING_DISPLAY
                if support.displays is not None and display not in support.displays:
                    display = None
                if display in DISPLAY_VALUES:
                    thinking["display"] = display
            fields["thinking"] = thinking

    effort = request.effort
    if effort is not None and "output_config" not in support.rejected_properties:
        if support.efforts is not None:
            effort = clamp_effort(effort, support.efforts)
        if effort is not None:
            fields["output_config"] = {"effort": effort}

    return fields or None


def describe_fields(fields: Optional[Dict[str, Any]]) -> str:
    """
    Describes a settings object in a few words, for the log.

    Args:
        fields: `additionalModelRequestFields` object, or None

    Returns:
        Short description, e.g. "thinking=adaptive, effort=high, display=summarized"

    Examples:
        >>> describe_fields({"thinking": {"type": "disabled"}})
        'thinking=disabled'
        >>> describe_fields(None)
        'none sent (the model does not take them)'
    """
    if not fields:
        return "none sent (the model does not take them)"

    parts: List[str] = []
    thinking = fields.get("thinking") or {}
    if thinking.get("type"):
        parts.append(f"thinking={thinking['type']}")
    effort = (fields.get("output_config") or {}).get("effort")
    if effort:
        parts.append(f"effort={effort}")
    if thinking.get("display"):
        parts.append(f"display={thinking['display']}")
    return ", ".join(parts)


@dataclass
class ReasoningPlan:
    """
    How reasoning is handled for one request.

    Attributes:
        native_fields: `additionalModelRequestFields` object to send, or None
        use_fake_reasoning: Whether fake reasoning (tag injection) may be applied.
            Still subject to the FAKE_REASONING setting and the client's own choice.
    """
    native_fields: Optional[Dict[str, Any]] = None
    use_fake_reasoning: bool = True


def plan_reasoning(
    model_id: str,
    request: Optional[ReasoningRequest],
    capabilities: Optional[ReasoningCapabilities] = None,
) -> ReasoningPlan:
    """
    Decides how reasoning is handled for one request.

    Native reasoning and fake reasoning are alternatives, never both:

    1. Native reasoning disabled, or the model is known to reject the settings:
       fake reasoning as before.
    2. The client asked for a reasoning setting and the model may accept it:
       the setting is sent natively, fake reasoning is skipped.
    3. The client asked for nothing and the model is known to reason natively:
       nothing is sent and fake reasoning is skipped - the model already thinks on its
       own, and on some models the injected instructions get the request declined.
    4. The client asked for nothing and nothing is known about the model:
       fake reasoning as before.

    Args:
        model_id: Kiro model id
        request: What the client asked for (None means nothing)
        capabilities: Registry to consult (defaults to the process-wide one)

    Returns:
        ReasoningPlan for the request
    """
    if not NATIVE_REASONING_ENABLED:
        return ReasoningPlan(native_fields=None, use_fake_reasoning=True)

    registry = capabilities if capabilities is not None else reasoning_capabilities
    support = registry.get(model_id)

    if support.supported is False:
        return ReasoningPlan(native_fields=None, use_fake_reasoning=True)

    if request is not None and request.is_specified:
        fields = build_additional_model_request_fields(request, support)
        logger.info(f"Reasoning settings for '{model_id}': {describe_fields(fields)}")
        return ReasoningPlan(native_fields=fields, use_fake_reasoning=False)

    if support.supported:
        return ReasoningPlan(native_fields=None, use_fake_reasoning=False)

    return ReasoningPlan(native_fields=None, use_fake_reasoning=True)


# ==================================================================================================
# Learning from Kiro's rejections
# ==================================================================================================

@dataclass
class RejectionOutcome:
    """
    Result of interpreting a 400 answer to a request that carried reasoning settings.

    Attributes:
        handled: True when the rejection was caused by the reasoning settings and the
            request should be resent
        fields: Corrected object to resend with; None means resend without the object
    """
    handled: bool
    fields: Optional[Dict[str, Any]] = None


def _parse_enumeration(message: str) -> List[str]:
    """
    Extracts the allowed values Kiro lists in a validation error.

    Args:
        message: Kiro error message

    Returns:
        Allowed values, or an empty list when the message lists none
    """
    match = _ENUMERATION_RE.search(message)
    if not match:
        return []
    return _ENUM_VALUE_RE.findall(match.group(1))


def interpret_rejection(
    model_id: str,
    sent_fields: Dict[str, Any],
    error_message: str,
    capabilities: Optional[ReasoningCapabilities] = None,
) -> RejectionOutcome:
    """
    Interprets Kiro's 400 answer to a request that carried reasoning settings.

    Kiro's wording, as observed on 2026-10-04:

    - "additionalModelRequestFields is not supported for this model"
    - "Invalid additionalModelRequestFields: does not have a value in the enumeration [...]"
      (the list names the allowed values, not the property - the property is recognised
      from the values)
    - "Invalid additionalModelRequestFields: property 'x' is not defined in the schema ..."
    - "Invalid additionalModelRequestFields: string found, object expected"

    What Kiro says is recorded in the registry, so the same mistake is not repeated.

    Args:
        model_id: Kiro model id
        sent_fields: The object that was rejected
        error_message: `message` of Kiro's error answer
        capabilities: Registry to update (defaults to the process-wide one)

    Returns:
        RejectionOutcome: not handled when the error is about something else
    """
    registry = capabilities if capabilities is not None else reasoning_capabilities

    if ADDITIONAL_FIELDS_KEY not in error_message:
        return RejectionOutcome(handled=False)

    support = registry.get(model_id)

    if "not supported" in error_message:
        registry.mark_unsupported(model_id)
        return RejectionOutcome(handled=True, fields=None)

    fields: Dict[str, Any] = json.loads(json.dumps(sent_fields))  # deep copy of plain JSON

    allowed = _parse_enumeration(error_message)
    if allowed:
        if any(value in DISPLAY_VALUES for value in allowed):
            support.displays = tuple(allowed)
            thinking = fields.get("thinking")
            if isinstance(thinking, dict) and thinking.get("display") not in allowed:
                thinking.pop("display", None)
            logger.info(f"Native reasoning: '{model_id}' accepts display values {allowed}.")
        elif any(value in THINKING_TYPES for value in allowed):
            support.thinking_types = tuple(allowed)
            thinking = fields.get("thinking")
            if isinstance(thinking, dict) and thinking.get("type") not in allowed:
                fields.pop("thinking", None)
            logger.info(f"Native reasoning: '{model_id}' accepts thinking types {allowed}.")
        else:
            support.efforts = tuple(allowed)
            output_config = fields.get("output_config")
            if isinstance(output_config, dict):
                requested = output_config.get("effort")
                clamped = clamp_effort(requested, allowed) if isinstance(requested, str) else None
                if clamped is None:
                    fields.pop("output_config", None)
                else:
                    output_config["effort"] = clamped
                    logger.info(
                        f"Native reasoning: '{model_id}' has no effort '{requested}', "
                        f"using '{clamped}' (allowed: {allowed})."
                    )

        if fields == sent_fields:
            # Kiro rejected the object but its list changes nothing we sent.
            # Resending the same thing would loop, so give up on the object.
            logger.warning(
                f"Native reasoning: could not correct settings for '{model_id}' "
                f"from Kiro's answer ({error_message}). Sending without them."
            )
            return RejectionOutcome(handled=True, fields=None)

        return RejectionOutcome(handled=True, fields=fields or None)

    undefined = _UNDEFINED_PROPERTY_RE.search(error_message)
    if undefined and undefined.group(1) in fields:
        name = undefined.group(1)
        support.rejected_properties.add(name)
        fields.pop(name, None)
        logger.info(f"Native reasoning: '{model_id}' has no '{name}' setting.")
        return RejectionOutcome(handled=True, fields=fields or None)

    logger.warning(
        f"Native reasoning: Kiro rejected the settings for '{model_id}' ({error_message}). "
        f"Sending without them."
    )
    return RejectionOutcome(handled=True, fields=None)


# ==================================================================================================
# Sending with negotiation
# ==================================================================================================

def get_payload_model_id(payload: Dict[str, Any]) -> str:
    """
    Reads the Kiro model id from a generateAssistantResponse payload.

    Args:
        payload: Kiro request payload

    Returns:
        Model id, or an empty string when the payload has none
    """
    conversation_state = payload.get("conversationState") or {}
    current_message = conversation_state.get("currentMessage") or {}
    user_input = current_message.get("userInputMessage") or {}
    model_id = user_input.get("modelId")
    return model_id if isinstance(model_id, str) else ""


async def _read_error_message(response: httpx.Response) -> str:
    """
    Reads the `message` of a Kiro error answer.

    The body is kept by httpx after the first read, so the caller can still read it.

    Args:
        response: Kiro error response

    Returns:
        Error message, or an empty string when the body is not the expected JSON
    """
    try:
        body = await response.aread()
    except httpx.HTTPError as error:
        logger.debug(f"Could not read Kiro error body: {error}")
        return ""

    try:
        data = json.loads(body.decode("utf-8", errors="replace"))
    except (json.JSONDecodeError, AttributeError):
        return ""

    message = data.get("message") if isinstance(data, dict) else None
    return message if isinstance(message, str) else ""


async def send_with_reasoning_negotiation(
    send: Callable[[], Awaitable[httpx.Response]],
    payload: Dict[str, Any],
    capabilities: Optional[ReasoningCapabilities] = None,
) -> httpx.Response:
    """
    Sends a Kiro request and, if Kiro rejects the reasoning settings, corrects and resends it.

    The payload is changed in place, so any later resend of the same payload (first-token
    retries) carries the corrected settings too.

    A model whose support is not known yet gets one extra safeguard: Kiro answers some
    malformed objects with a bare "Improperly formed request" that does not mention the
    settings. For such a model the request is resent once without the settings; if that
    succeeds, the settings were the cause and the model is remembered as unsupported.

    Args:
        send: Coroutine function that sends `payload` and returns the response
        payload: Kiro request payload (mutated when the settings are corrected)
        capabilities: Registry to consult and update (defaults to the process-wide one)

    Returns:
        The final response - successful, or the error to report to the client
    """
    registry = capabilities if capabilities is not None else reasoning_capabilities
    response = await send()

    if ADDITIONAL_FIELDS_KEY not in payload:
        return response

    model_id = get_payload_model_id(payload)

    for round_number in range(MAX_NEGOTIATION_ROUNDS + 1):
        if response.status_code != 400 or ADDITIONAL_FIELDS_KEY not in payload:
            break

        error_message = await _read_error_message(response)
        outcome = interpret_rejection(model_id, payload[ADDITIONAL_FIELDS_KEY], error_message, registry)

        if not outcome.handled:
            if registry.is_supported(model_id) is not None:
                # A model that is known either way: this 400 is about something else.
                break

            logger.info(
                f"Native reasoning: Kiro rejected a request to '{model_id}', whose support for "
                f"reasoning settings is not known yet. Resending once without them."
            )
            removed_fields = payload.pop(ADDITIONAL_FIELDS_KEY)
            retry_response = await send()
            if retry_response.status_code == 200:
                await _close_response(response)
                registry.mark_unsupported(model_id)
                return retry_response

            # The settings were not the cause: report the original error, restore the payload.
            await _close_response(retry_response)
            payload[ADDITIONAL_FIELDS_KEY] = removed_fields
            return response

        new_fields = outcome.fields
        if round_number == MAX_NEGOTIATION_ROUNDS:
            logger.warning(
                f"Native reasoning: settings for '{model_id}' still rejected after "
                f"{MAX_NEGOTIATION_ROUNDS} corrections. Sending without them."
            )
            new_fields = None

        if new_fields:
            payload[ADDITIONAL_FIELDS_KEY] = new_fields
        else:
            payload.pop(ADDITIONAL_FIELDS_KEY, None)

        await _close_response(response)
        response = await send()

    if response.status_code == 200 and ADDITIONAL_FIELDS_KEY in payload:
        registry.mark_supported(model_id)

    return response


async def _close_response(response: httpx.Response) -> None:
    """
    Closes a response that will not be used, without letting cleanup errors escape.

    Args:
        response: Response to close
    """
    try:
        await response.aclose()
    except (httpx.HTTPError, RuntimeError) as error:
        logger.debug(f"Error closing rejected response: {error}")
