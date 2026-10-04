# -*- coding: utf-8 -*-

"""
Unit tests for native reasoning support (kiro/reasoning.py).

Tests for:
- Translating client reasoning settings into Kiro's vocabulary
- Building the additionalModelRequestFields object
- Deciding between native and fake reasoning per request
- Learning a model's limits from Kiro's own rejections
- Resending a rejected request with corrected settings

The Kiro error messages used here are copied verbatim from real answers
recorded on 2026-10-04.
"""

import json
from unittest.mock import AsyncMock

import httpx
import pytest

from kiro.reasoning import (
    ADDITIONAL_FIELDS_KEY,
    KIRO_EFFORT_LEVELS,
    MAX_NEGOTIATION_ROUNDS,
    ModelReasoningSupport,
    ReasoningCapabilities,
    ReasoningPlan,
    ReasoningRequest,
    build_additional_model_request_fields,
    clamp_effort,
    describe_fields,
    get_payload_model_id,
    interpret_rejection,
    normalize_effort,
    plan_reasoning,
    reasoning_capabilities,
    reasoning_from_anthropic,
    reasoning_from_openai,
    send_with_reasoning_negotiation,
)


# ==================================================================================================
# Real Kiro answers
# ==================================================================================================

KIRO_NOT_SUPPORTED = "additionalModelRequestFields is not supported for this model"
KIRO_EFFORT_ENUM_FULL = (
    'Invalid additionalModelRequestFields: does not have a value in the enumeration '
    '["low", "medium", "high", "xhigh", "max"]'
)
KIRO_EFFORT_ENUM_NO_XHIGH = (
    'Invalid additionalModelRequestFields: does not have a value in the enumeration '
    '["low", "medium", "high", "max"]'
)
KIRO_THINKING_ENUM = (
    'Invalid additionalModelRequestFields: does not have a value in the enumeration '
    '["adaptive", "disabled"]'
)
KIRO_DISPLAY_ENUM = (
    'Invalid additionalModelRequestFields: does not have a value in the enumeration '
    '["summarized", "omitted"]'
)
KIRO_UNDEFINED_PROPERTY = (
    "Invalid additionalModelRequestFields: property 'something_else' is not defined in the "
    "schema and the schema does not allow additional properties"
)
KIRO_WRONG_TYPE = "Invalid additionalModelRequestFields: string found, object expected"
KIRO_GENERIC = "Improperly formed request."


# ==================================================================================================
# Helpers
# ==================================================================================================

def make_response(status_code: int, message: str = "", raw_body: bytes = None) -> AsyncMock:
    """Creates a mock Kiro response with the given status and error message."""
    response = AsyncMock()
    response.status_code = status_code
    if raw_body is None:
        raw_body = json.dumps({"message": message, "reason": "REQUEST_BODY_INVALID"}).encode()
    response.aread = AsyncMock(return_value=raw_body)
    response.aclose = AsyncMock()
    return response


def make_payload(model_id: str, fields: dict = None) -> dict:
    """Creates a minimal Kiro payload, optionally with reasoning settings."""
    payload = {
        "conversationState": {
            "currentMessage": {"userInputMessage": {"content": "Hi", "modelId": model_id}}
        }
    }
    if fields is not None:
        payload[ADDITIONAL_FIELDS_KEY] = fields
    return payload


def make_sender(responses: list) -> AsyncMock:
    """Creates a send() coroutine function returning the given responses in order."""
    return AsyncMock(side_effect=responses)


# ==================================================================================================
# Tests for normalize_effort()
# ==================================================================================================

class TestNormalizeEffort:
    """Tests for normalize_effort()."""

    @pytest.mark.parametrize("level", KIRO_EFFORT_LEVELS)
    def test_kiro_levels_pass_through(self, level):
        """
        What it does: Verifies every Kiro effort level is returned unchanged.
        Purpose: Ensure the levels Kiro accepts are never altered.
        """
        print(f"Action: normalize_effort({level!r})...")
        assert normalize_effort(level) == level

    def test_minimal_becomes_low(self):
        """
        What it does: Verifies "minimal" maps to "low".
        Purpose: Kiro has no "minimal"; the pi SDK makes the same choice for adaptive models.
        """
        print("Action: normalize_effort('minimal')...")
        assert normalize_effort("minimal") == "low"

    @pytest.mark.parametrize("value", ["HIGH", " xhigh ", "Max", "\tMinimal\n"])
    def test_case_and_whitespace_are_ignored(self, value):
        """
        What it does: Verifies case and surrounding whitespace do not matter.
        Purpose: Ensure sloppy client values still map to a level.
        """
        print(f"Action: normalize_effort({value!r})...")
        result = normalize_effort(value)
        print(f"Result: {result!r}")
        assert result in KIRO_EFFORT_LEVELS

    @pytest.mark.parametrize("value", ["none", "off", "disabled", "NONE"])
    def test_off_values_are_not_an_effort(self, value):
        """
        What it does: Verifies "off" names return None.
        Purpose: "Off" is a thinking type, not an effort level - it must not be sent as one.
        """
        print(f"Action: normalize_effort({value!r})...")
        assert normalize_effort(value) is None

    @pytest.mark.parametrize("value", ["bogus", "", "   ", "ultra", "high!", "1"])
    def test_unknown_values_return_none(self, value):
        """
        What it does: Verifies unknown names return None.
        Purpose: An unknown value sent to Kiro fails the whole request with HTTP 400.
        """
        print(f"Action: normalize_effort({value!r})...")
        assert normalize_effort(value) is None

    @pytest.mark.parametrize("value", [None, 3, 2.5, True, ["high"], {"effort": "high"}])
    def test_non_string_values_return_none(self, value):
        """
        What it does: Verifies non-string values return None instead of raising.
        Purpose: Client JSON can carry anything in this field.
        """
        print(f"Action: normalize_effort({value!r})...")
        assert normalize_effort(value) is None


# ==================================================================================================
# Tests for reasoning_from_openai()
# ==================================================================================================

class TestReasoningFromOpenai:
    """Tests for reasoning_from_openai()."""

    def test_missing_parameter_is_unspecified(self):
        """
        What it does: Verifies an absent reasoning_effort gives an unspecified request.
        Purpose: Nothing must be sent to Kiro when the client asked for nothing.
        """
        result = reasoning_from_openai(None)
        print(f"Result: {result}")
        assert result == ReasoningRequest()
        assert result.is_specified is False

    def test_none_disables_thinking(self):
        """
        What it does: Verifies "none" turns thinking off.
        Purpose: This is how an OpenAI client says "Off".
        """
        result = reasoning_from_openai("none")
        print(f"Result: {result}")
        assert result.thinking == "disabled"
        assert result.effort is None
        assert result.is_specified is True

    @pytest.mark.parametrize("value, expected", [
        ("minimal", "low"),
        ("low", "low"),
        ("medium", "medium"),
        ("high", "high"),
        ("xhigh", "xhigh"),
        ("max", "max"),
    ])
    def test_levels_enable_adaptive_thinking(self, value, expected):
        """
        What it does: Verifies every level maps to adaptive thinking at that effort.
        Purpose: Ensure the full range of client levels reaches Kiro.
        """
        result = reasoning_from_openai(value)
        print(f"{value!r} -> {result}")
        assert result.thinking == "adaptive"
        assert result.effort == expected

    @pytest.mark.parametrize("value", ["", "   ", "bogus", 5, {"a": 1}])
    def test_garbage_is_unspecified(self, value):
        """
        What it does: Verifies unusable values give an unspecified request.
        Purpose: A bad value must not turn thinking on, off, or fail the request.
        """
        result = reasoning_from_openai(value)
        print(f"{value!r} -> {result}")
        assert result.is_specified is False

    def test_display_is_never_set(self):
        """
        What it does: Verifies an OpenAI request never chooses a display.
        Purpose: OpenAI clients cannot express it; the configured default applies later.
        """
        assert reasoning_from_openai("high").display is None


# ==================================================================================================
# Tests for reasoning_from_anthropic()
# ==================================================================================================

class TestReasoningFromAnthropic:
    """Tests for reasoning_from_anthropic()."""

    def test_nothing_set_is_unspecified(self):
        """
        What it does: Verifies no parameters give an unspecified request.
        Purpose: Nothing must be sent to Kiro when the client asked for nothing.
        """
        result = reasoning_from_anthropic(None, None)
        print(f"Result: {result}")
        assert result.is_specified is False

    def test_adaptive_with_effort(self):
        """
        What it does: Verifies thinking adaptive plus output_config.effort.
        Purpose: This is what the pi SDK sends for claude-sonnet-5.
        """
        result = reasoning_from_anthropic({"type": "adaptive", "display": "summarized"}, {"effort": "xhigh"})
        print(f"Result: {result}")
        assert result == ReasoningRequest(thinking="adaptive", effort="xhigh", display="summarized")

    def test_disabled(self):
        """
        What it does: Verifies thinking disabled.
        Purpose: This is how an Anthropic client says "Off".
        """
        result = reasoning_from_anthropic({"type": "disabled"}, None)
        print(f"Result: {result}")
        assert result.thinking == "disabled"
        assert result.effort is None

    def test_budget_based_thinking_becomes_adaptive(self):
        """
        What it does: Verifies {"type": "enabled", "budget_tokens": N} becomes adaptive.
        Purpose: Kiro has no token budget; the request must still turn thinking on.
        """
        result = reasoning_from_anthropic({"type": "enabled", "budget_tokens": 8000}, None)
        print(f"Result: {result}")
        assert result.thinking == "adaptive"
        assert result.effort is None

    def test_effort_message_wins_over_top_level_effort(self):
        """
        What it does: Verifies an effort-only system message overrides output_config.
        Purpose: The pi SDK sends a fixed top-level "high" and the real level in the message.
        """
        result = reasoning_from_anthropic({"type": "adaptive"}, {"effort": "high"}, ["low"])
        print(f"Result: {result}")
        assert result.effort == "low"

    def test_last_effort_message_wins(self):
        """
        What it does: Verifies the last of several effort messages is used.
        Purpose: Each message changes the effort from that point on; the answer being
                 generated comes after the last one.
        """
        result = reasoning_from_anthropic({"type": "adaptive"}, None, ["low", "max", "medium"])
        print(f"Result: {result}")
        assert result.effort == "medium"

    def test_invalid_last_effort_message_falls_back_to_previous(self):
        """
        What it does: Verifies an unusable last effort does not erase an earlier valid one.
        Purpose: One bad value must not silently reset the user's chosen level.
        """
        result = reasoning_from_anthropic({"type": "adaptive"}, {"effort": "high"}, ["max", "bogus"])
        print(f"Result: {result}")
        assert result.effort == "max"

    def test_all_effort_messages_invalid_falls_back_to_top_level(self):
        """
        What it does: Verifies top-level effort is used when no message effort is usable.
        Purpose: Ensure the fallback chain ends at output_config.
        """
        result = reasoning_from_anthropic(None, {"effort": "medium"}, ["bogus", None, 7])
        print(f"Result: {result}")
        assert result.effort == "medium"

    def test_effort_without_thinking_type_enables_thinking(self):
        """
        What it does: Verifies an effort alone implies adaptive thinking.
        Purpose: On claude-sonnet-5 an effort alone does not switch thinking on in Kiro.
        """
        result = reasoning_from_anthropic(None, {"effort": "high"})
        print(f"Result: {result}")
        assert result.thinking == "adaptive"

    def test_disabled_is_kept_when_effort_is_present(self):
        """
        What it does: Verifies thinking disabled survives alongside an effort.
        Purpose: An explicit "off" must not be overridden by an effort level.
        """
        result = reasoning_from_anthropic({"type": "disabled"}, {"effort": "high"})
        print(f"Result: {result}")
        assert result.thinking == "disabled"
        assert result.effort == "high"

    def test_minimal_effort_message_becomes_low(self):
        """
        What it does: Verifies "minimal" in an effort message maps to "low".
        Purpose: Same mapping on every path the effort can arrive by.
        """
        assert reasoning_from_anthropic(None, None, ["minimal"]).effort == "low"

    @pytest.mark.parametrize("display, expected", [
        ("summarized", "summarized"),
        ("omitted", "omitted"),
        ("updates", None),
        ("", None),
        (None, None),
        (5, None),
    ])
    def test_display_is_taken_only_when_kiro_knows_it(self, display, expected):
        """
        What it does: Verifies only "summarized" and "omitted" are accepted as display.
        Purpose: Any other value fails the whole request in Kiro.
        """
        result = reasoning_from_anthropic({"type": "adaptive", "display": display}, None)
        print(f"display={display!r} -> {result.display!r}")
        assert result.display == expected

    @pytest.mark.parametrize("thinking", ["adaptive", 1, ["adaptive"], {"type": "bogus"}, {}])
    def test_malformed_thinking_is_ignored(self, thinking):
        """
        What it does: Verifies a malformed thinking parameter gives an unspecified request.
        Purpose: Bad input must not turn thinking on or off by accident.
        """
        result = reasoning_from_anthropic(thinking, None)
        print(f"thinking={thinking!r} -> {result}")
        assert result.is_specified is False

    @pytest.mark.parametrize("output_config", ["high", 1, ["high"], {}, {"effort": None}, {"format": {}}])
    def test_malformed_output_config_is_ignored(self, output_config):
        """
        What it does: Verifies a malformed output_config gives no effort.
        Purpose: Bad input must not raise or invent an effort.
        """
        result = reasoning_from_anthropic(None, output_config)
        print(f"output_config={output_config!r} -> {result}")
        assert result.effort is None
        assert result.is_specified is False


# ==================================================================================================
# Tests for clamp_effort()
# ==================================================================================================

class TestClampEffort:
    """Tests for clamp_effort()."""

    def test_allowed_level_is_kept(self):
        """
        What it does: Verifies an allowed level is returned unchanged.
        Purpose: No change when nothing needs changing.
        """
        assert clamp_effort("high", ["low", "medium", "high", "max"]) == "high"

    def test_missing_level_goes_down_not_up(self):
        """
        What it does: Verifies "xhigh" becomes "high" on a model without "xhigh".
        Purpose: The gateway must never ask for more thinking than the client did -
                 claude-sonnet-4.6 has "max" but not "xhigh".
        """
        result = clamp_effort("xhigh", ["low", "medium", "high", "max"])
        print(f"Result: {result}")
        assert result == "high"

    def test_request_below_everything_allowed_takes_lowest(self):
        """
        What it does: Verifies the lowest allowed level is used when the request is below it.
        Purpose: Thinking was asked for; the closest available level is the lowest one.
        """
        assert clamp_effort("low", ["high", "max"]) == "high"

    def test_order_of_allowed_list_does_not_matter(self):
        """
        What it does: Verifies the result does not depend on how Kiro orders its list.
        Purpose: The ranking comes from the gateway, not from the error message.
        """
        assert clamp_effort("xhigh", ["max", "low", "high", "medium"]) == "high"

    def test_max_on_model_without_max(self):
        """
        What it does: Verifies "max" falls to the highest level available below it.
        Purpose: Ensure the top of the range clamps correctly.
        """
        assert clamp_effort("max", ["low", "medium"]) == "medium"

    @pytest.mark.parametrize("allowed", [[], ["turbo", "eco"], [""]])
    def test_no_known_allowed_level_returns_none(self, allowed):
        """
        What it does: Verifies None when the model allows no level the gateway knows.
        Purpose: The effort must then be left out rather than guessed.
        """
        assert clamp_effort("high", allowed) is None

    def test_unknown_requested_level_returns_none(self):
        """
        What it does: Verifies None for a requested level the gateway does not know.
        Purpose: It cannot be ranked, so it cannot be clamped.
        """
        assert clamp_effort("turbo", ["low", "high"]) is None

    def test_unknown_values_in_allowed_list_are_ignored(self):
        """
        What it does: Verifies unknown allowed values do not disturb clamping.
        Purpose: Kiro may add levels the gateway has not heard of.
        """
        assert clamp_effort("xhigh", ["low", "turbo", "high"]) == "high"


# ==================================================================================================
# Tests for ReasoningCapabilities
# ==================================================================================================

class TestReasoningCapabilities:
    """Tests for the per-model registry."""

    def test_known_models_start_as_supported(self):
        """
        What it does: Verifies models given at construction are supported.
        Purpose: Ensure the configured list takes effect from the first request.
        """
        registry = ReasoningCapabilities(["claude-opus-5"])
        assert registry.is_supported("claude-opus-5") is True

    def test_unknown_model_is_none(self):
        """
        What it does: Verifies an unseen model is neither supported nor unsupported.
        Purpose: "Not known yet" is a distinct state with its own behaviour.
        """
        registry = ReasoningCapabilities(["claude-opus-5"])
        assert registry.is_supported("brand-new-model") is None

    def test_is_supported_does_not_create_a_record(self):
        """
        What it does: Verifies asking about a model does not register it.
        Purpose: Reading must not change state.
        """
        registry = ReasoningCapabilities()
        registry.is_supported("x")
        assert "x" not in registry._models

    def test_mark_unsupported_overrides_the_configured_list(self):
        """
        What it does: Verifies Kiro's answer wins over the configured list.
        Purpose: The list is a starting point; Kiro is the authority.
        """
        registry = ReasoningCapabilities(["claude-opus-5"])
        registry.mark_unsupported("claude-opus-5")
        assert registry.is_supported("claude-opus-5") is False

    def test_mark_supported_after_unsupported(self):
        """
        What it does: Verifies a model can become supported again.
        Purpose: Kiro may start accepting the settings for a model later.
        """
        registry = ReasoningCapabilities()
        registry.mark_unsupported("m")
        registry.mark_supported("m")
        assert registry.is_supported("m") is True

    def test_get_returns_the_same_mutable_record(self):
        """
        What it does: Verifies get() returns a shared record.
        Purpose: What is learned through one reference must be seen through another.
        """
        registry = ReasoningCapabilities()
        registry.get("m").efforts = ("low",)
        assert registry.get("m").efforts == ("low",)

    def test_reset_forgets_everything_learned(self):
        """
        What it does: Verifies reset() discards learned state and reseeds.
        Purpose: Tests and restarts must begin from a known state.
        """
        registry = ReasoningCapabilities(["a"])
        registry.mark_unsupported("a")
        registry.get("b").efforts = ("low",)
        registry.reset(["c"])
        assert registry.is_supported("a") is None
        assert registry.is_supported("b") is None
        assert registry.is_supported("c") is True

    def test_registries_do_not_share_state(self):
        """
        What it does: Verifies two registries are independent.
        Purpose: Guard against a shared mutable default.
        """
        first, second = ReasoningCapabilities(), ReasoningCapabilities()
        first.mark_unsupported("m")
        assert second.is_supported("m") is None

    def test_records_do_not_share_rejected_properties(self):
        """
        What it does: Verifies each record has its own rejected-properties set.
        Purpose: Guard against a shared mutable default on the dataclass.
        """
        first, second = ModelReasoningSupport(), ModelReasoningSupport()
        first.rejected_properties.add("thinking")
        assert second.rejected_properties == set()

    def test_process_registry_is_seeded_from_defaults(self):
        """
        What it does: Verifies the process-wide registry knows the verified models.
        Purpose: claude-opus-5 must be treated as native from the very first request -
                 fake reasoning gets its requests declined upstream.
        """
        for model_id in ("claude-opus-5", "claude-sonnet-5", "claude-opus-4.8", "claude-sonnet-4.6"):
            print(f"Checking {model_id}...")
            assert reasoning_capabilities.is_supported(model_id) is True
        assert reasoning_capabilities.is_supported("claude-haiku-4.5") is None


# ==================================================================================================
# Tests for build_additional_model_request_fields()
# ==================================================================================================

class TestBuildAdditionalModelRequestFields:
    """Tests for build_additional_model_request_fields()."""

    def test_unspecified_request_builds_nothing(self):
        """
        What it does: Verifies nothing is built when the client asked for nothing.
        Purpose: The model must then behave as Kiro configures it by default.
        """
        assert build_additional_model_request_fields(ReasoningRequest(), ModelReasoningSupport()) is None

    def test_adaptive_with_effort(self):
        """
        What it does: Verifies the full object for "think at this level".
        Purpose: This exact shape was accepted by Kiro for every native model.
        """
        fields = build_additional_model_request_fields(
            ReasoningRequest(thinking="adaptive", effort="high"), ModelReasoningSupport()
        )
        print(f"Fields: {fields}")
        assert fields == {
            "thinking": {"type": "adaptive", "display": "summarized"},
            "output_config": {"effort": "high"},
        }

    def test_disabled_has_no_display_and_no_effort(self):
        """
        What it does: Verifies "off" produces only the thinking type.
        Purpose: A display makes no sense without thinking.
        """
        fields = build_additional_model_request_fields(
            ReasoningRequest(thinking="disabled"), ModelReasoningSupport()
        )
        print(f"Fields: {fields}")
        assert fields == {"thinking": {"type": "disabled"}}

    def test_effort_alone_turns_thinking_on(self):
        """
        What it does: Verifies an effort without a thinking type adds adaptive thinking.
        Purpose: On claude-sonnet-5 an effort alone leaves thinking off.
        """
        fields = build_additional_model_request_fields(
            ReasoningRequest(effort="low"), ModelReasoningSupport()
        )
        assert fields["thinking"]["type"] == "adaptive"
        assert fields["output_config"] == {"effort": "low"}

    def test_client_display_wins_over_default(self):
        """
        What it does: Verifies the client's display overrides the default.
        Purpose: An Anthropic client that asks for "omitted" must get it.
        """
        fields = build_additional_model_request_fields(
            ReasoningRequest(thinking="adaptive", display="omitted"),
            ModelReasoningSupport(),
            default_display="summarized",
        )
        assert fields["thinking"]["display"] == "omitted"

    def test_default_display_comes_from_setting(self, monkeypatch):
        """
        What it does: Verifies NATIVE_REASONING_DISPLAY is used when nothing else is given.
        Purpose: Ensure the setting is read at call time, not frozen at import.
        """
        monkeypatch.setattr("kiro.reasoning.NATIVE_REASONING_DISPLAY", "omitted")
        fields = build_additional_model_request_fields(
            ReasoningRequest(thinking="adaptive"), ModelReasoningSupport()
        )
        print(f"Fields: {fields}")
        assert fields["thinking"]["display"] == "omitted"

    def test_only_keys_kiro_defines_are_produced(self):
        """
        What it does: Verifies the object contains nothing but the known keys.
        Purpose: Any other key inside `thinking` makes Kiro answer with a bare
                 "Improperly formed request" that names no cause.
        """
        fields = build_additional_model_request_fields(
            ReasoningRequest(thinking="adaptive", effort="max", display="summarized"),
            ModelReasoningSupport(),
        )
        assert set(fields) == {"thinking", "output_config"}
        assert set(fields["thinking"]) == {"type", "display"}
        assert set(fields["output_config"]) == {"effort"}

    def test_known_effort_limits_are_applied(self):
        """
        What it does: Verifies a learned effort list clamps the request up front.
        Purpose: A value Kiro rejected once must not be sent twice.
        """
        support = ModelReasoningSupport(efforts=("low", "medium", "high", "max"))
        fields = build_additional_model_request_fields(
            ReasoningRequest(thinking="adaptive", effort="xhigh"), support
        )
        assert fields["output_config"] == {"effort": "high"}

    def test_effort_dropped_when_model_allows_no_known_level(self):
        """
        What it does: Verifies the effort is left out when nothing allowed is known.
        Purpose: Thinking can still be switched on without an effort.
        """
        support = ModelReasoningSupport(efforts=("turbo",))
        fields = build_additional_model_request_fields(
            ReasoningRequest(thinking="adaptive", effort="high"), support
        )
        print(f"Fields: {fields}")
        assert "output_config" not in fields
        assert fields["thinking"]["type"] == "adaptive"

    def test_thinking_type_the_model_lacks_is_left_out(self):
        """
        What it does: Verifies "disabled" is not sent to a model that cannot be disabled.
        Purpose: Some models always think; the choice is then left to the model.
        """
        support = ModelReasoningSupport(thinking_types=("adaptive",))
        fields = build_additional_model_request_fields(ReasoningRequest(thinking="disabled"), support)
        print(f"Fields: {fields}")
        assert fields is None

    def test_display_the_model_lacks_is_left_out(self):
        """
        What it does: Verifies a display the model does not accept is not sent.
        Purpose: The thinking type must still go through.
        """
        support = ModelReasoningSupport(displays=("omitted",))
        fields = build_additional_model_request_fields(
            ReasoningRequest(thinking="adaptive", display="summarized"), support
        )
        assert fields == {"thinking": {"type": "adaptive"}}

    def test_rejected_properties_are_not_sent(self):
        """
        What it does: Verifies properties the model's schema lacks are left out.
        Purpose: A property Kiro rejected once must not be sent twice.
        """
        support = ModelReasoningSupport(rejected_properties={"thinking"})
        fields = build_additional_model_request_fields(
            ReasoningRequest(thinking="adaptive", effort="high"), support
        )
        assert fields == {"output_config": {"effort": "high"}}

    def test_everything_rejected_builds_nothing(self):
        """
        What it does: Verifies None when both properties are rejected.
        Purpose: An empty object must not be sent.
        """
        support = ModelReasoningSupport(rejected_properties={"thinking", "output_config"})
        fields = build_additional_model_request_fields(
            ReasoningRequest(thinking="adaptive", effort="high"), support
        )
        assert fields is None


# ==================================================================================================
# Tests for describe_fields()
# ==================================================================================================

class TestDescribeFields:
    """Tests for describe_fields() - the one-line summary written to the log."""

    def test_full_object(self):
        """
        What it does: Describes a complete settings object.
        Purpose: The log line is how a user checks that the chosen level reached Kiro.
        """
        fields = {"thinking": {"type": "adaptive", "display": "summarized"}, "output_config": {"effort": "xhigh"}}
        assert describe_fields(fields) == "thinking=adaptive, effort=xhigh, display=summarized"

    def test_disabled(self):
        """
        What it does: Describes "thinking off".
        Purpose: Only what is set must be mentioned.
        """
        assert describe_fields({"thinking": {"type": "disabled"}}) == "thinking=disabled"

    def test_effort_only(self):
        """
        What it does: Describes an object that has only an effort.
        Purpose: A model may lack the thinking property.
        """
        assert describe_fields({"output_config": {"effort": "low"}}) == "effort=low"

    @pytest.mark.parametrize("fields", [None, {}])
    def test_nothing_to_send(self, fields):
        """
        What it does: Describes an absent object.
        Purpose: The log must say plainly that nothing was sent, not print "None".
        """
        assert "none sent" in describe_fields(fields)

    @pytest.mark.parametrize("fields", [{"thinking": None}, {"output_config": None}, {"thinking": {}}])
    def test_odd_shapes_do_not_raise(self, fields):
        """
        What it does: Describes malformed objects.
        Purpose: A log helper must never be the thing that fails a request.
        """
        assert isinstance(describe_fields(fields), str)


# ==================================================================================================
# Tests for plan_reasoning()
# ==================================================================================================

class TestPlanReasoning:
    """Tests for plan_reasoning() - the choice between native and fake reasoning."""

    def test_native_disabled_always_plans_fake_reasoning(self, monkeypatch):
        """
        What it does: Verifies NATIVE_REASONING=false restores the old behaviour.
        Purpose: Users must be able to switch the feature off completely.
        """
        monkeypatch.setattr("kiro.reasoning.NATIVE_REASONING_ENABLED", False)
        plan = plan_reasoning("claude-opus-5", ReasoningRequest(thinking="adaptive", effort="high"))
        print(f"Plan: {plan}")
        assert plan == ReasoningPlan(native_fields=None, use_fake_reasoning=True)

    def test_setting_for_known_model_goes_native(self):
        """
        What it does: Verifies a client setting for a native model is sent natively.
        Purpose: This is the main path for claude-opus-5 and claude-sonnet-5.
        """
        plan = plan_reasoning("claude-opus-5", ReasoningRequest(thinking="adaptive", effort="high"))
        print(f"Plan: {plan}")
        assert plan.native_fields["output_config"] == {"effort": "high"}
        assert plan.use_fake_reasoning is False

    def test_no_setting_for_known_model_sends_nothing_and_skips_fake(self):
        """
        What it does: Verifies a native model gets neither settings nor fake reasoning.
        Purpose: The injected instructions get claude-opus-5 requests declined by Kiro,
                 so they must not be added just because the client said nothing.
        """
        plan = plan_reasoning("claude-opus-5", ReasoningRequest())
        print(f"Plan: {plan}")
        assert plan == ReasoningPlan(native_fields=None, use_fake_reasoning=False)

    def test_none_request_is_treated_as_no_setting(self):
        """
        What it does: Verifies a missing request object behaves like an empty one.
        Purpose: Callers that do not pass a request must not crash.
        """
        assert plan_reasoning("claude-opus-5", None) == ReasoningPlan(None, False)

    def test_setting_for_unknown_model_is_tried_natively(self):
        """
        What it does: Verifies an unknown model is given the settings.
        Purpose: New Kiro models must work without editing a list; Kiro's answer
                 then decides.
        """
        plan = plan_reasoning("claude-future-9", ReasoningRequest(thinking="adaptive", effort="low"))
        print(f"Plan: {plan}")
        assert plan.native_fields is not None
        assert plan.use_fake_reasoning is False

    def test_no_setting_for_unknown_model_keeps_fake_reasoning(self):
        """
        What it does: Verifies an unknown model with no client setting behaves as before.
        Purpose: Existing setups with other models must not change.
        """
        plan = plan_reasoning("claude-haiku-4.5", ReasoningRequest())
        assert plan == ReasoningPlan(native_fields=None, use_fake_reasoning=True)

    def test_unsupported_model_keeps_fake_reasoning_even_with_setting(self):
        """
        What it does: Verifies a model that rejected the settings falls back to fake reasoning.
        Purpose: Fake reasoning is the only reasoning such a model can have.
        """
        reasoning_capabilities.mark_unsupported("claude-haiku-4.5")
        plan = plan_reasoning("claude-haiku-4.5", ReasoningRequest(thinking="adaptive", effort="high"))
        print(f"Plan: {plan}")
        assert plan == ReasoningPlan(native_fields=None, use_fake_reasoning=True)

    def test_explicit_off_for_known_model_goes_native(self):
        """
        What it does: Verifies "off" is sent natively.
        Purpose: claude-opus-5 thinks by default; "off" must really switch it off.
        """
        plan = plan_reasoning("claude-opus-5", ReasoningRequest(thinking="disabled"))
        assert plan.native_fields == {"thinking": {"type": "disabled"}}
        assert plan.use_fake_reasoning is False

    def test_custom_registry_is_used(self):
        """
        What it does: Verifies an explicitly passed registry is consulted.
        Purpose: Keep the function testable without the process-wide state.
        """
        registry = ReasoningCapabilities()
        registry.mark_unsupported("claude-opus-5")
        plan = plan_reasoning("claude-opus-5", ReasoningRequest(thinking="adaptive"), registry)
        assert plan.use_fake_reasoning is True

    def test_learned_limits_shape_the_plan(self):
        """
        What it does: Verifies learned effort limits are applied in the plan.
        Purpose: After one rejection the corrected value is used straight away.
        """
        reasoning_capabilities.get("claude-sonnet-4.6").efforts = ("low", "medium", "high", "max")
        plan = plan_reasoning("claude-sonnet-4.6", ReasoningRequest(thinking="adaptive", effort="xhigh"))
        assert plan.native_fields["output_config"] == {"effort": "high"}


# ==================================================================================================
# Tests for interpret_rejection()
# ==================================================================================================

class TestInterpretRejection:
    """Tests for interpret_rejection(), using Kiro's real error messages."""

    def setup_method(self):
        """Gives every test its own registry."""
        self.registry = ReasoningCapabilities()
        self.sent = {
            "thinking": {"type": "adaptive", "display": "summarized"},
            "output_config": {"effort": "xhigh"},
        }

    def test_not_supported_marks_model_and_drops_object(self):
        """
        What it does: Verifies "not supported for this model" is learned.
        Purpose: claude-haiku-4.5 and older models answer this; the settings must not
                 be sent to them again.
        """
        outcome = interpret_rejection("claude-haiku-4.5", self.sent, KIRO_NOT_SUPPORTED, self.registry)
        print(f"Outcome: {outcome}")
        assert outcome.handled is True
        assert outcome.fields is None
        assert self.registry.is_supported("claude-haiku-4.5") is False

    def test_effort_enumeration_clamps_and_records(self):
        """
        What it does: Verifies an effort list clamps the effort and is remembered.
        Purpose: claude-sonnet-4.6 has no "xhigh".
        """
        outcome = interpret_rejection("claude-sonnet-4.6", self.sent, KIRO_EFFORT_ENUM_NO_XHIGH, self.registry)
        print(f"Outcome: {outcome}")
        assert outcome.handled is True
        assert outcome.fields["output_config"] == {"effort": "high"}
        assert outcome.fields["thinking"] == self.sent["thinking"]
        assert self.registry.get("claude-sonnet-4.6").efforts == ("low", "medium", "high", "max")

    def test_thinking_enumeration_drops_unsupported_type(self):
        """
        What it does: Verifies a thinking-type list removes a type the model lacks.
        Purpose: A model that cannot be disabled must still get the effort.
        """
        sent = {"thinking": {"type": "disabled"}, "output_config": {"effort": "low"}}
        message = (
            'Invalid additionalModelRequestFields: does not have a value in the enumeration ["adaptive"]'
        )
        outcome = interpret_rejection("m", sent, message, self.registry)
        print(f"Outcome: {outcome}")
        assert outcome.fields == {"output_config": {"effort": "low"}}
        assert self.registry.get("m").thinking_types == ("adaptive",)

    def test_display_enumeration_drops_unsupported_display(self):
        """
        What it does: Verifies a display list removes a display the model lacks.
        Purpose: The property is recognised from the listed values - Kiro does not name it.
        """
        sent = {"thinking": {"type": "adaptive", "display": "updates"}}
        outcome = interpret_rejection("m", sent, KIRO_DISPLAY_ENUM, self.registry)
        print(f"Outcome: {outcome}")
        assert outcome.fields == {"thinking": {"type": "adaptive"}}
        assert self.registry.get("m").displays == ("summarized", "omitted")

    def test_undefined_property_is_removed_and_remembered(self):
        """
        What it does: Verifies a property the schema lacks is removed.
        Purpose: A model may define `output_config` but not `thinking`, or the reverse.
        """
        message = (
            "Invalid additionalModelRequestFields: property 'thinking' is not defined in the "
            "schema and the schema does not allow additional properties"
        )
        outcome = interpret_rejection("m", self.sent, message, self.registry)
        print(f"Outcome: {outcome}")
        assert outcome.fields == {"output_config": {"effort": "xhigh"}}
        assert self.registry.get("m").rejected_properties == {"thinking"}

    def test_undefined_property_not_in_object_drops_everything(self):
        """
        What it does: Verifies an undefined property the gateway never sent drops the object.
        Purpose: The message cannot be acted on; sending without settings is the safe result.
        """
        outcome = interpret_rejection("m", self.sent, KIRO_UNDEFINED_PROPERTY, self.registry)
        print(f"Outcome: {outcome}")
        assert outcome.handled is True
        assert outcome.fields is None

    def test_wrong_type_drops_everything(self):
        """
        What it does: Verifies an unrecognised validation error drops the object.
        Purpose: Any rejection of the settings must end with a request that works.
        """
        outcome = interpret_rejection("m", self.sent, KIRO_WRONG_TYPE, self.registry)
        assert outcome.handled is True
        assert outcome.fields is None

    def test_unrelated_error_is_not_handled(self):
        """
        What it does: Verifies an error that does not mention the settings is left alone.
        Purpose: Other 400s (bad history, too long input) must reach the client unchanged.
        """
        outcome = interpret_rejection("m", self.sent, KIRO_GENERIC, self.registry)
        print(f"Outcome: {outcome}")
        assert outcome.handled is False
        assert self.registry.is_supported("m") is None

    def test_empty_message_is_not_handled(self):
        """
        What it does: Verifies an empty message is not handled.
        Purpose: An unreadable error body must not trigger a resend.
        """
        assert interpret_rejection("m", self.sent, "", self.registry).handled is False

    def test_enumeration_that_changes_nothing_drops_the_object(self):
        """
        What it does: Verifies a rejection whose list already contains our value drops the object.
        Purpose: Resending the identical request would loop forever.
        """
        sent = {"thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}}
        outcome = interpret_rejection("m", sent, KIRO_EFFORT_ENUM_FULL, self.registry)
        print(f"Outcome: {outcome}")
        assert outcome.handled is True
        assert outcome.fields is None

    def test_effort_enumeration_without_known_levels_removes_effort(self):
        """
        What it does: Verifies the effort is removed when Kiro lists only unknown levels.
        Purpose: Thinking can still be requested without an effort.
        """
        message = 'Invalid additionalModelRequestFields: does not have a value in the enumeration ["eco", "turbo"]'
        outcome = interpret_rejection("m", self.sent, message, self.registry)
        print(f"Outcome: {outcome}")
        assert outcome.fields == {"thinking": self.sent["thinking"]}

    def test_sent_object_is_not_mutated(self):
        """
        What it does: Verifies the rejected object is left untouched.
        Purpose: The caller compares and may restore it.
        """
        before = json.loads(json.dumps(self.sent))
        interpret_rejection("m", self.sent, KIRO_EFFORT_ENUM_NO_XHIGH, self.registry)
        assert self.sent == before

    def test_enumeration_with_empty_list_falls_back_to_dropping(self):
        """
        What it does: Verifies a malformed enumeration message drops the object.
        Purpose: A message the gateway cannot parse must not crash it.
        """
        message = "Invalid additionalModelRequestFields: does not have a value in the enumeration []"
        outcome = interpret_rejection("m", self.sent, message, self.registry)
        assert outcome.handled is True
        assert outcome.fields is None

    def test_defaults_to_process_registry(self):
        """
        What it does: Verifies the process-wide registry is updated when none is passed.
        Purpose: This is how the running gateway remembers what it learned.
        """
        interpret_rejection("claude-haiku-4.5", self.sent, KIRO_NOT_SUPPORTED)
        assert reasoning_capabilities.is_supported("claude-haiku-4.5") is False


# ==================================================================================================
# Tests for get_payload_model_id()
# ==================================================================================================

class TestGetPayloadModelId:
    """Tests for get_payload_model_id()."""

    def test_reads_model_id(self):
        """
        What it does: Verifies the model id is read from the payload.
        Purpose: The registry is keyed by Kiro model id.
        """
        assert get_payload_model_id(make_payload("claude-opus-5")) == "claude-opus-5"

    @pytest.mark.parametrize("payload", [
        {},
        {"conversationState": None},
        {"conversationState": {"currentMessage": None}},
        {"conversationState": {"currentMessage": {"userInputMessage": {}}}},
        {"conversationState": {"currentMessage": {"userInputMessage": {"modelId": 5}}}},
    ])
    def test_malformed_payload_returns_empty_string(self, payload):
        """
        What it does: Verifies a payload without a usable model id gives "".
        Purpose: The function must never raise on an odd payload.
        """
        assert get_payload_model_id(payload) == ""


# ==================================================================================================
# Tests for send_with_reasoning_negotiation()
# ==================================================================================================

class TestSendWithReasoningNegotiation:
    """Tests for send_with_reasoning_negotiation()."""

    def setup_method(self):
        """Gives every test its own registry and a full settings object."""
        self.registry = ReasoningCapabilities(["claude-opus-5", "claude-sonnet-4.6"])
        self.fields = {
            "thinking": {"type": "adaptive", "display": "summarized"},
            "output_config": {"effort": "xhigh"},
        }

    @pytest.mark.asyncio
    async def test_payload_without_settings_is_sent_once(self):
        """
        What it does: Verifies a request without settings is passed through untouched.
        Purpose: Requests that do not use the feature must not pay for it - even when
                 Kiro answers 400.
        """
        payload = make_payload("claude-opus-5")
        error = make_response(400, KIRO_GENERIC)
        send = make_sender([error])

        result = await send_with_reasoning_negotiation(send, payload, self.registry)

        assert result is error
        assert send.await_count == 1
        error.aread.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_success_marks_unknown_model_supported(self):
        """
        What it does: Verifies a 200 with settings teaches that the model accepts them.
        Purpose: New models become native without any configuration.
        """
        payload = make_payload("claude-future-9", dict(self.fields))
        ok = make_response(200)
        send = make_sender([ok])

        result = await send_with_reasoning_negotiation(send, payload, self.registry)

        assert result is ok
        assert send.await_count == 1
        assert self.registry.is_supported("claude-future-9") is True

    @pytest.mark.asyncio
    async def test_effort_rejection_is_corrected_and_resent(self):
        """
        What it does: Verifies a rejected effort is clamped and the request resent.
        Purpose: "Extra High" on claude-sonnet-4.6 must work, not fail.
        """
        payload = make_payload("claude-sonnet-4.6", json.loads(json.dumps(self.fields)))
        rejected = make_response(400, KIRO_EFFORT_ENUM_NO_XHIGH)
        ok = make_response(200)
        send = make_sender([rejected, ok])

        result = await send_with_reasoning_negotiation(send, payload, self.registry)

        print(f"Final settings: {payload[ADDITIONAL_FIELDS_KEY]}")
        assert result is ok
        assert send.await_count == 2
        assert payload[ADDITIONAL_FIELDS_KEY]["output_config"] == {"effort": "high"}
        rejected.aclose.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_payload_is_corrected_in_place(self):
        """
        What it does: Verifies the same payload object carries the corrected settings.
        Purpose: First-token retries resend this object; they must not resend the
                 rejected value.
        """
        payload = make_payload("claude-sonnet-4.6", json.loads(json.dumps(self.fields)))
        original_identity = id(payload)
        send = make_sender([make_response(400, KIRO_EFFORT_ENUM_NO_XHIGH), make_response(200)])

        await send_with_reasoning_negotiation(send, payload, self.registry)

        assert id(payload) == original_identity
        assert payload[ADDITIONAL_FIELDS_KEY]["output_config"]["effort"] == "high"

    @pytest.mark.asyncio
    async def test_unsupported_model_is_resent_without_settings(self):
        """
        What it does: Verifies "not supported" removes the settings and resends.
        Purpose: A reasoning level chosen for claude-haiku-4.5 must not fail the request.
        """
        payload = make_payload("claude-haiku-4.5", dict(self.fields))
        send = make_sender([make_response(400, KIRO_NOT_SUPPORTED), make_response(200)])

        result = await send_with_reasoning_negotiation(send, payload, self.registry)

        assert result.status_code == 200
        assert ADDITIONAL_FIELDS_KEY not in payload
        assert self.registry.is_supported("claude-haiku-4.5") is False

    @pytest.mark.asyncio
    async def test_unsupported_model_is_not_marked_supported_by_the_resend(self):
        """
        What it does: Verifies the successful resend without settings does not flip the model.
        Purpose: Only a success *with* settings proves support.
        """
        payload = make_payload("claude-haiku-4.5", dict(self.fields))
        send = make_sender([make_response(400, KIRO_NOT_SUPPORTED), make_response(200)])

        await send_with_reasoning_negotiation(send, payload, self.registry)

        assert self.registry.is_supported("claude-haiku-4.5") is False

    @pytest.mark.asyncio
    async def test_unrelated_400_on_known_model_is_returned_untouched(self):
        """
        What it does: Verifies an unrelated 400 for a known model is not retried.
        Purpose: "Improperly formed request" has many causes; a model already known to
                 accept the settings must not have them blamed.
        """
        payload = make_payload("claude-opus-5", json.loads(json.dumps(self.fields)))
        error = make_response(400, KIRO_GENERIC)
        send = make_sender([error])

        result = await send_with_reasoning_negotiation(send, payload, self.registry)

        assert result is error
        assert send.await_count == 1
        assert payload[ADDITIONAL_FIELDS_KEY] == self.fields
        assert self.registry.is_supported("claude-opus-5") is True

    @pytest.mark.asyncio
    async def test_unknown_model_generic_400_resent_without_settings_succeeds(self):
        """
        What it does: Verifies an unknown model that answers a bare 400 is retried once
                      without the settings, and remembered as unsupported when that works.
        Purpose: Kiro answers some malformed objects without naming the cause.
        """
        payload = make_payload("mystery-model", dict(self.fields))
        first = make_response(400, KIRO_GENERIC)
        ok = make_response(200)
        send = make_sender([first, ok])

        result = await send_with_reasoning_negotiation(send, payload, self.registry)

        assert result is ok
        assert send.await_count == 2
        assert ADDITIONAL_FIELDS_KEY not in payload
        assert self.registry.is_supported("mystery-model") is False
        first.aclose.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_unknown_model_generic_400_twice_returns_original_error(self):
        """
        What it does: Verifies that when the resend also fails, the original error is
                      returned and the payload restored.
        Purpose: The settings were not the cause - the client must see the real error,
                 and the model must not be marked unsupported.
        """
        payload = make_payload("mystery-model", json.loads(json.dumps(self.fields)))
        first = make_response(400, KIRO_GENERIC)
        second = make_response(400, KIRO_GENERIC)
        send = make_sender([first, second])

        result = await send_with_reasoning_negotiation(send, payload, self.registry)

        assert result is first
        assert send.await_count == 2
        assert payload[ADDITIONAL_FIELDS_KEY] == self.fields
        assert self.registry.is_supported("mystery-model") is None
        second.aclose.assert_awaited_once()
        first.aclose.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_two_different_rejections_are_both_corrected(self):
        """
        What it does: Verifies two rejections in a row are each corrected.
        Purpose: Kiro names one problem per answer; display and effort can both be wrong.
        """
        fields = {"thinking": {"type": "adaptive", "display": "updates"}, "output_config": {"effort": "xhigh"}}
        payload = make_payload("claude-sonnet-4.6", fields)
        send = make_sender([
            make_response(400, KIRO_DISPLAY_ENUM),
            make_response(400, KIRO_EFFORT_ENUM_NO_XHIGH),
            make_response(200),
        ])

        result = await send_with_reasoning_negotiation(send, payload, self.registry)

        print(f"Final settings: {payload[ADDITIONAL_FIELDS_KEY]}")
        assert result.status_code == 200
        assert send.await_count == 3
        assert payload[ADDITIONAL_FIELDS_KEY] == {
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": "high"},
        }

    @pytest.mark.asyncio
    async def test_endless_rejections_stop_and_drop_the_settings(self):
        """
        What it does: Verifies a model that keeps rejecting ends with a request without
                      settings after a bounded number of attempts.
        Purpose: Guard against an endless loop if Kiro's messages ever stop making sense.
        """
        payload = make_payload("claude-opus-5", {"thinking": {"type": "adaptive", "display": "summarized"},
                                                  "output_config": {"effort": "max"}})
        # Each answer removes one thing, then Kiro keeps complaining about what is left.
        responses = [
            make_response(400, 'Invalid additionalModelRequestFields: does not have a value in the enumeration ["omitted"]'),
            make_response(400, 'Invalid additionalModelRequestFields: does not have a value in the enumeration ["low"]'),
            make_response(400, 'Invalid additionalModelRequestFields: does not have a value in the enumeration ["disabled"]'),
            make_response(400, KIRO_WRONG_TYPE),
            make_response(200),
            make_response(200),
        ]
        send = make_sender(responses)

        result = await send_with_reasoning_negotiation(send, payload, self.registry)

        print(f"Sends: {send.await_count}, payload keys: {list(payload)}")
        assert result.status_code == 200
        assert send.await_count <= MAX_NEGOTIATION_ROUNDS + 2
        assert ADDITIONAL_FIELDS_KEY not in payload

    @pytest.mark.asyncio
    async def test_resend_that_fails_for_another_reason_is_returned(self):
        """
        What it does: Verifies an error after a correction is returned as it is.
        Purpose: A 500 after the settings were fixed is a different problem and the
                 client must see it.
        """
        payload = make_payload("claude-sonnet-4.6", json.loads(json.dumps(self.fields)))
        server_error = make_response(500, "Internal error")
        send = make_sender([make_response(400, KIRO_EFFORT_ENUM_NO_XHIGH), server_error])

        result = await send_with_reasoning_negotiation(send, payload, self.registry)

        assert result is server_error
        assert send.await_count == 2

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status_code", [401, 403, 429, 500, 503])
    async def test_non_400_errors_are_not_negotiated(self, status_code):
        """
        What it does: Verifies other error statuses are returned without reading the body.
        Purpose: Only a 400 can be about the settings.
        """
        payload = make_payload("claude-opus-5", dict(self.fields))
        error = make_response(status_code, KIRO_NOT_SUPPORTED)
        send = make_sender([error])

        result = await send_with_reasoning_negotiation(send, payload, self.registry)

        assert result is error
        assert send.await_count == 1
        assert ADDITIONAL_FIELDS_KEY in payload
        assert self.registry.is_supported("claude-opus-5") is True

    @pytest.mark.asyncio
    @pytest.mark.parametrize("raw_body", [b"", b"not json", b"[]", b'"text"', b'{"message": 5}', b"\xff\xfe"])
    async def test_unreadable_error_body_on_known_model_is_returned(self, raw_body):
        """
        What it does: Verifies a 400 whose body is not the expected JSON is returned as it is.
        Purpose: The gateway must not crash on, or act on, a body it cannot read.
        """
        payload = make_payload("claude-opus-5", dict(self.fields))
        error = make_response(400, raw_body=raw_body)
        send = make_sender([error])

        result = await send_with_reasoning_negotiation(send, payload, self.registry)

        assert result is error
        assert send.await_count == 1

    @pytest.mark.asyncio
    async def test_error_while_reading_body_is_survived(self):
        """
        What it does: Verifies a network error while reading the error body is not fatal.
        Purpose: The original response must still reach the caller.
        """
        payload = make_payload("claude-opus-5", dict(self.fields))
        error = make_response(400)
        error.aread = AsyncMock(side_effect=httpx.ReadError("connection lost"))
        send = make_sender([error])

        result = await send_with_reasoning_negotiation(send, payload, self.registry)

        assert result is error

    @pytest.mark.asyncio
    async def test_error_while_closing_rejected_response_is_survived(self):
        """
        What it does: Verifies a failure to close the rejected response does not stop the resend.
        Purpose: Cleanup problems must not turn a recoverable rejection into a failure.
        """
        payload = make_payload("claude-sonnet-4.6", json.loads(json.dumps(self.fields)))
        rejected = make_response(400, KIRO_EFFORT_ENUM_NO_XHIGH)
        rejected.aclose = AsyncMock(side_effect=RuntimeError("already closed"))
        ok = make_response(200)
        send = make_sender([rejected, ok])

        result = await send_with_reasoning_negotiation(send, payload, self.registry)

        assert result is ok

    @pytest.mark.asyncio
    async def test_send_exception_propagates(self):
        """
        What it does: Verifies an exception from send() is not swallowed.
        Purpose: Network failures are handled by the routes' failover logic.
        """
        payload = make_payload("claude-opus-5", dict(self.fields))
        send = AsyncMock(side_effect=httpx.ConnectError("no route"))

        with pytest.raises(httpx.ConnectError):
            await send_with_reasoning_negotiation(send, payload, self.registry)

    @pytest.mark.asyncio
    async def test_error_body_stays_readable_for_the_caller(self):
        """
        What it does: Verifies the caller can still read the body of a returned error.
        Purpose: The routes read it to build the error for the client.
        """
        payload = make_payload("claude-opus-5", dict(self.fields))
        error = make_response(400, KIRO_GENERIC)
        send = make_sender([error])

        result = await send_with_reasoning_negotiation(send, payload, self.registry)
        body = await result.aread()

        assert json.loads(body)["message"] == KIRO_GENERIC

    @pytest.mark.asyncio
    async def test_defaults_to_process_registry(self):
        """
        What it does: Verifies the process-wide registry is used when none is passed.
        Purpose: This is the call the routes make.
        """
        payload = make_payload("claude-haiku-4.5", dict(self.fields))
        send = make_sender([make_response(400, KIRO_NOT_SUPPORTED), make_response(200)])

        await send_with_reasoning_negotiation(send, payload)

        assert reasoning_capabilities.is_supported("claude-haiku-4.5") is False
