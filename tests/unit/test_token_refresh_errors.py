# -*- coding: utf-8 -*-

"""
Unit tests for kiro/token_refresh_errors.py.

Covers classification of failed token renewals: throttling must never be mistaken for a
rejected sign-in (AWS SSO OIDC sends both as HTTP 400), unknown or malformed answers must
still produce a usable description, and the exception must stay compatible with code that
handles the raw httpx.HTTPStatusError.
"""

import pytest
import httpx

from kiro.token_refresh_errors import (
    CLIENT_REJECTED_ERROR_CODES,
    MAX_DESCRIPTION_LENGTH,
    THROTTLING_ERROR_CODES,
    TOKEN_REFRESH_FAILURE_HTTP_CODE,
    USER_MESSAGES,
    RefreshErrorKind,
    TokenRefreshError,
    classify_token_refresh_error,
    normalize_error_code,
)


OIDC_URL = "https://oidc.eu-west-1.amazonaws.com/token"
KIRO_DESKTOP_URL = "https://prod.us-east-1.auth.desktop.kiro.dev/refreshToken"


def _answer(status_code: int, body=None, *, text: str = None, url: str = OIDC_URL) -> httpx.Response:
    """
    Builds a sign-in service answer.

    Args:
        status_code: HTTP status
        body: JSON body (dict, list, ...) or None
        text: Raw body text, used instead of body
        url: Address the request went to

    Returns:
        httpx.Response bound to a POST request
    """
    request = httpx.Request("POST", url)
    if text is not None:
        return httpx.Response(status_code, text=text, request=request)
    if body is None:
        return httpx.Response(status_code, request=request)
    return httpx.Response(status_code, json=body, request=request)


class TestNormalizeErrorCode:
    """Tests for normalize_error_code()."""

    @pytest.mark.parametrize("code, expected", [
        ("slow_down", "slowdown"),
        ("SlowDownException", "slowdown"),
        ("com.amazonaws.ssooidc#SlowDownException", "slowdown"),
        ("invalid_grant", "invalidgrant"),
        ("InvalidGrantException", "invalidgrant"),
        ("invalid-client", "invalidclient"),
        ("  Throttling  ", "throttling"),
        ("TooManyRequestsException", "toomanyrequests"),
        ("Exception", ""),
        ("", ""),
    ])
    def test_normalizes_both_spellings(self, code, expected):
        """
        What it does: Normalizes OAuth codes and SDK exception names.
        Purpose: Ensure "slow_down" and "SlowDownException" are recognized as the same code.
        """
        print(f"Action: normalize_error_code({code!r})")
        result = normalize_error_code(code)
        print(f"Verification: {result!r} == {expected!r}")
        assert result == expected


class TestClassifyThrottling:
    """Throttling must be recognized whatever the status code says."""

    def test_slow_down_with_http_400_is_throttling(self):
        """
        What it does: Classifies the exact answer seen in production on 2026-12-15.
        Purpose: Ensure an HTTP 400 "slow_down" is not treated as a rejected refresh token.
        """
        print("Setup: AWS SSO OIDC answer from the incident...")
        answer = _answer(400, {
            "error": "slow_down",
            "error_description": "Too many requests from Identity Center instance",
            "location": None,
            "reason": None,
        })

        print("Action: Classifying...")
        info = classify_token_refresh_error(answer)

        print(f"Verification: kind={info.kind}")
        assert info.kind == RefreshErrorKind.THROTTLED
        assert info.is_retryable is True
        assert info.error_code == "slow_down"
        assert info.description == "Too many requests from Identity Center instance"
        assert info.status_code == 400

    @pytest.mark.parametrize("code", ["SlowDownException", "com.amazonaws.ssooidc#SlowDownException", "Throttling", "TooManyRequests"])
    def test_sdk_spellings_in_type_field(self, code):
        """
        What it does: Puts the throttling code in "__type", as AWS JSON protocols do.
        Purpose: Ensure throttling is recognized in either spelling and field.
        """
        print(f"Setup: __type={code}...")
        info = classify_token_refresh_error(_answer(400, {"__type": code, "message": "Slow down"}))
        print(f"Verification: kind={info.kind}")
        assert info.kind == RefreshErrorKind.THROTTLED
        assert info.description == "Slow down"

    def test_http_429_without_body_is_throttling(self):
        """
        What it does: Classifies a bare HTTP 429.
        Purpose: Ensure throttling by status code alone is recognized (Kiro Desktop Auth).
        """
        info = classify_token_refresh_error(_answer(429, url=KIRO_DESKTOP_URL))
        print(f"Verification: kind={info.kind}")
        assert info.kind == RefreshErrorKind.THROTTLED
        assert info.error_code is None

    def test_throttling_code_wins_over_server_error_status(self):
        """
        What it does: Sends "slow_down" with HTTP 503.
        Purpose: Ensure the explicit code decides, not the status class.
        """
        info = classify_token_refresh_error(_answer(503, {"error": "slow_down"}))
        assert info.kind == RefreshErrorKind.THROTTLED


class TestClassifyRejections:
    """Rejected tokens and registrations."""

    @pytest.mark.parametrize("code", ["invalid_grant", "expired_token", "invalid_request", "access_denied", "InvalidGrantException"])
    def test_rejected_token_codes(self, code):
        """
        What it does: Classifies the codes AWS uses for an unusable refresh token.
        Purpose: Ensure they ask for a new sign-in and are not retried.
        """
        info = classify_token_refresh_error(_answer(400, {"error": code}))
        print(f"Verification: {code} -> {info.kind}")
        assert info.kind == RefreshErrorKind.TOKEN_REJECTED
        assert info.is_retryable is False
        assert "Sign in to Kiro again" in info.user_message

    @pytest.mark.parametrize("code", ["invalid_client", "unauthorized_client", "InvalidClientException", "UnauthorizedClientException"])
    def test_rejected_client_codes(self, code):
        """
        What it does: Classifies codes for an unusable client registration.
        Purpose: Ensure the message points at the device registration.
        """
        info = classify_token_refresh_error(_answer(401, {"error": code}))
        print(f"Verification: {code} -> {info.kind}")
        assert info.kind == RefreshErrorKind.CLIENT_REJECTED
        assert info.is_retryable is False
        assert "registration" in info.user_message

    @pytest.mark.parametrize("status_code", [400, 401, 403])
    def test_unknown_client_errors_mean_rejected_token(self, status_code):
        """
        What it does: Classifies 4xx answers without a recognized code.
        Purpose: Ensure the safe default is "sign in again", not "retry".
        """
        info = classify_token_refresh_error(_answer(status_code, {"message": "Invalid refresh token"}, url=KIRO_DESKTOP_URL))
        assert info.kind == RefreshErrorKind.TOKEN_REJECTED
        assert info.description == "Invalid refresh token"
        assert info.error_code is None


class TestClassifyServerErrors:
    """Server failures of the sign-in service."""

    @pytest.mark.parametrize("status_code", [500, 502, 503, 504])
    def test_5xx_is_server_error(self, status_code):
        """
        What it does: Classifies 5xx answers without a throttling code.
        Purpose: Ensure they count as temporary.
        """
        info = classify_token_refresh_error(_answer(status_code, text="Internal Server Error"))
        assert info.kind == RefreshErrorKind.SERVER_ERROR
        assert info.is_retryable is True


class TestClassifyMalformedAnswers:
    """Answers the classifier must survive."""

    @pytest.mark.parametrize("text", ["", "not json", "{cut", "[1, 2]", "\"just a string\"", "null", "42"])
    def test_body_that_is_not_an_object(self, text):
        """
        What it does: Classifies answers whose body is not a JSON object.
        Purpose: Ensure classification falls back to the status code without raising.
        """
        info = classify_token_refresh_error(_answer(400, text=text))
        print(f"Verification: {text!r} -> {info.kind}")
        assert info.kind == RefreshErrorKind.TOKEN_REJECTED
        assert info.error_code is None

    def test_non_string_fields_are_ignored(self):
        """
        What it does: Sends error fields of the wrong type.
        Purpose: Ensure only text values are used.
        """
        info = classify_token_refresh_error(_answer(400, {"error": 7, "error_description": ["x"], "message": None}))
        assert info.error_code is None
        assert info.description is None

    def test_blank_code_falls_back_to_next_field(self):
        """
        What it does: Sends an empty "error" and the code in "__type".
        Purpose: Ensure blank values do not hide a usable one.
        """
        info = classify_token_refresh_error(_answer(400, {"error": "  ", "__type": "SlowDownException"}))
        assert info.kind == RefreshErrorKind.THROTTLED
        assert info.error_code == "SlowDownException"

    def test_long_description_is_shortened(self):
        """
        What it does: Sends a huge description.
        Purpose: Ensure logs cannot be flooded by one answer.
        """
        info = classify_token_refresh_error(_answer(400, {"error": "invalid_grant", "error_description": "x" * 5000}))
        assert len(info.description) == MAX_DESCRIPTION_LENGTH + 3
        assert info.description.endswith("...")

    def test_response_without_request(self):
        """
        What it does: Classifies a response that has no request attached.
        Purpose: Ensure the address falls back to a neutral text instead of raising.
        """
        info = classify_token_refresh_error(httpx.Response(400, json={"error": "slow_down"}))
        assert info.url == "the sign-in service"
        assert info.kind == RefreshErrorKind.THROTTLED

    def test_query_string_is_not_kept(self):
        """
        What it does: Classifies an answer to a URL with a query string.
        Purpose: Ensure nothing after "?" reaches the logs.
        """
        info = classify_token_refresh_error(_answer(400, {"error": "slow_down"}, url=OIDC_URL + "?secret=1"))
        assert info.url == OIDC_URL
        assert "secret" not in info.technical_details


class TestTokenRefreshErrorInfo:
    """Tests for the description itself."""

    def test_technical_details_with_code_and_description(self):
        """
        What it does: Formats the log summary.
        Purpose: Ensure status, address, code and description are all present.
        """
        info = classify_token_refresh_error(_answer(400, {"error": "slow_down", "error_description": "Too many"}))
        assert info.technical_details == f"HTTP 400 from {OIDC_URL}: slow_down - Too many"

    def test_technical_details_without_code(self):
        """
        What it does: Formats the summary of an answer with only a message.
        Purpose: Ensure the description is still shown.
        """
        info = classify_token_refresh_error(_answer(401, {"message": "Nope"}))
        assert info.technical_details == f"HTTP 401 from {OIDC_URL}: Nope"

    def test_technical_details_bare(self):
        """
        What it does: Formats the summary of an empty answer.
        Purpose: Ensure no dangling separators.
        """
        info = classify_token_refresh_error(_answer(500))
        assert info.technical_details == f"HTTP 500 from {OIDC_URL}"

    @pytest.mark.parametrize("kind", list(RefreshErrorKind))
    def test_every_kind_has_a_message_and_503(self, kind):
        """
        What it does: Checks the message table.
        Purpose: Ensure no kind is left without an actionable message, and the gateway
                 answers 503 (not 401, which clients read as a wrong API key, nor 502/504,
                 which the routes read as network errors).
        """
        assert USER_MESSAGES[kind].strip()
        assert TOKEN_REFRESH_FAILURE_HTTP_CODE == 503

    def test_throttling_message_says_it_is_temporary(self):
        """
        What it does: Reads the throttling message.
        Purpose: Ensure users are told to wait, not to sign in again.
        """
        message = USER_MESSAGES[RefreshErrorKind.THROTTLED]
        assert "temporarily" in message
        assert "Sign in" not in message

    def test_code_sets_do_not_overlap(self):
        """
        What it does: Compares the code sets.
        Purpose: Ensure one code cannot mean two kinds.
        """
        assert not (THROTTLING_ERROR_CODES & CLIENT_REJECTED_ERROR_CODES)


class TestTokenRefreshError:
    """Tests for the exception."""

    @staticmethod
    def _raw_error(status_code: int, body: dict) -> httpx.HTTPStatusError:
        """
        Builds the raw error a failed renewal raises.

        Args:
            status_code: HTTP status
            body: JSON body

        Returns:
            httpx.HTTPStatusError
        """
        answer = _answer(status_code, body)
        return httpx.HTTPStatusError("failed", request=answer.request, response=answer)

    def test_is_an_http_status_error(self):
        """
        What it does: Checks the exception type.
        Purpose: Ensure existing `except httpx.HTTPStatusError` handlers still catch it.
        """
        error = TokenRefreshError.from_status_error(self._raw_error(400, {"error": "slow_down"}))
        assert isinstance(error, httpx.HTTPStatusError)
        assert error.response.status_code == 400
        assert error.request.url == OIDC_URL
        assert error.info.kind == RefreshErrorKind.THROTTLED

    def test_from_status_error_keeps_a_classified_error(self):
        """
        What it does: Classifies an already classified error.
        Purpose: Ensure wrapping twice returns the same object.
        """
        error = TokenRefreshError.from_status_error(self._raw_error(400, {"error": "invalid_grant"}))
        assert TokenRefreshError.from_status_error(error) is error

    def test_message_is_the_technical_summary(self):
        """
        What it does: Reads str() of the exception.
        Purpose: Ensure logs show what the service said.
        """
        error = TokenRefreshError.from_status_error(self._raw_error(400, {"error": "invalid_grant", "error_description": "gone"}))
        assert str(error) == f"HTTP 400 from {OIDC_URL}: invalid_grant - gone"

    def test_renewed_copy_is_independent(self):
        """
        What it does: Makes a copy for raising again.
        Purpose: Ensure each raise uses a new object with the same description, so the
                 remembered failure's traceback does not grow.
        """
        error = TokenRefreshError.from_status_error(self._raw_error(400, {"error": "slow_down"}))
        copy = error.renewed()
        assert copy is not error
        assert copy.info == error.info
        assert copy.response is error.response
        assert copy.__traceback__ is None
