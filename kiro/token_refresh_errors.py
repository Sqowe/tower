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
Classification of failed access-token renewals.

The gateway renews its Kiro access token at one of two sign-in services:
- AWS SSO OIDC CreateToken (https://oidc.{region}.amazonaws.com/token) for IAM Identity
  Center, Builder ID and Enterprise Kiro IDE sign-ins
- Kiro Desktop Auth (https://prod.{region}.auth.desktop.kiro.dev/refreshToken) for social
  sign-ins

Both answer a failed renewal with an HTTP error. The status code alone does not say what
went wrong: AWS SSO OIDC answers HTTP 400 both when the refresh token is no longer valid
("invalid_grant") and when it is throttling the caller ("slow_down", "Too many requests from
Identity Center instance"). The two need opposite handling: a rejected token calls for a new
sign-in, while throttling is temporary and only calls for waiting. This module tells them
apart and turns each into an actionable message.

Error codes are matched in both spellings AWS uses: the OAuth form in the response body
("slow_down", "invalid_grant") and the SDK exception name ("SlowDownException",
"InvalidGrantException"). See the CreateToken API reference:
https://docs.aws.amazon.com/singlesignon/latest/OIDCAPIReference/API_CreateToken.html

Architecture:
- RefreshErrorKind: what kind of failure the sign-in service reported
- TokenRefreshErrorInfo: structured description with a user-facing message
- classify_token_refresh_error(): reads a failed renewal response
- TokenRefreshError: exception carrying the description; a subclass of
  httpx.HTTPStatusError, so existing handlers of the raw error keep working
"""

import json
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, FrozenSet, Optional

import httpx


class RefreshErrorKind(str, Enum):
    """
    Kind of failure reported by a sign-in service when renewing the access token.

    THROTTLED: The service is limiting how often tokens are renewed. Temporary.
    TOKEN_REJECTED: The refresh token is no longer valid (sign-in ended or was replaced).
    CLIENT_REJECTED: The device's client registration is no longer accepted.
    SERVER_ERROR: The service failed internally. Temporary.
    """
    THROTTLED = "throttled"
    TOKEN_REJECTED = "token_rejected"
    CLIENT_REJECTED = "client_rejected"
    SERVER_ERROR = "server_error"


# Error codes in normalized form (lowercase, no underscores, no "Exception" suffix).
# "slow_down" and "SlowDownException" both normalize to "slowdown".
THROTTLING_ERROR_CODES: FrozenSet[str] = frozenset({
    "slowdown",
    "throttling",
    "toomanyrequests",
})

CLIENT_REJECTED_ERROR_CODES: FrozenSet[str] = frozenset({
    "invalidclient",
    "unauthorizedclient",
})

# HTTP status the gateway answers its own client with when no usable token can be had.
# 503 says "the gateway cannot serve this right now" without suggesting that the client's
# own API key is wrong (401) or that the network failed (502/504, which the routes treat as
# network errors).
TOKEN_REFRESH_FAILURE_HTTP_CODE: int = 503

# Longest error description kept for logs, so a large unexpected body cannot flood them.
MAX_DESCRIPTION_LENGTH: int = 300

USER_MESSAGES: Dict[RefreshErrorKind, str] = {
    RefreshErrorKind.THROTTLED: (
        "Kiro's sign-in service is temporarily limiting how often the access token can be "
        "renewed (it answered \"too many requests\"). This is not a problem with your sign-in. "
        "Wait about half a minute and send the request again. If it keeps happening, another "
        "app that uses the same sign-in (Kiro IDE, kiro-cli or a second gateway) may be "
        "renewing the token very often."
    ),
    RefreshErrorKind.TOKEN_REJECTED: (
        "Kiro's sign-in service refused to renew the access token: the sign-in has ended or "
        "was replaced by a newer one. Sign in to Kiro again (Kiro IDE or kiro-cli). If the "
        "gateway reads its credentials from a file or the kiro-cli database, it picks up the "
        "new sign-in automatically; if it uses REFRESH_TOKEN from .env, update it and restart "
        "the gateway."
    ),
    RefreshErrorKind.CLIENT_REJECTED: (
        "Kiro's sign-in service no longer accepts this device's sign-in registration (it may "
        "have expired). Sign in to Kiro again; that creates a new registration, and the "
        "gateway picks it up from the credentials file automatically."
    ),
    RefreshErrorKind.SERVER_ERROR: (
        "Kiro's sign-in service failed while renewing the access token. This is usually "
        "temporary - send the request again in a few seconds."
    ),
}


@dataclass(frozen=True)
class TokenRefreshErrorInfo:
    """
    Structured description of a failed token renewal.

    Attributes:
        kind: What kind of failure the sign-in service reported
        status_code: HTTP status of the sign-in service's answer
        error_code: Error code from the answer, as sent (e.g. "slow_down"), if any
        description: Error description from the answer, if any
        url: Address of the sign-in service that answered
        user_message: Actionable message for the gateway's client
        is_retryable: Whether trying again later may succeed without a new sign-in
        suggested_http_code: HTTP status for the gateway's own answer to its client
    """
    kind: RefreshErrorKind
    status_code: int
    error_code: Optional[str]
    description: Optional[str]
    url: str
    user_message: str
    is_retryable: bool
    suggested_http_code: int

    @property
    def technical_details(self) -> str:
        """
        One-line summary for logs; holds no credentials.

        Returns:
            Summary such as "HTTP 400 from https://oidc.../token: slow_down - Too many requests"
        """
        summary = f"HTTP {self.status_code} from {self.url}"
        if self.error_code:
            summary += f": {self.error_code}"
            if self.description:
                summary += f" - {self.description}"
        elif self.description:
            summary += f": {self.description}"
        return summary


def normalize_error_code(error_code: str) -> str:
    """
    Brings both spellings of an AWS error code to one form.

    Args:
        error_code: Code as sent, e.g. "slow_down", "SlowDownException" or
                    "com.amazonaws.ssooidc#SlowDownException"

    Returns:
        Lowercase code without namespace, underscores, hyphens or "Exception" suffix,
        e.g. "slowdown"

    Examples:
        >>> normalize_error_code("slow_down")
        'slowdown'
        >>> normalize_error_code("InvalidGrantException")
        'invalidgrant'
    """
    code = error_code.rsplit("#", 1)[-1].strip().lower()
    code = code.replace("_", "").replace("-", "")
    if code.endswith("exception"):
        code = code[: -len("exception")]
    return code


def _read_error_body(response: httpx.Response) -> Dict[str, Any]:
    """
    Parses the JSON body of a sign-in service error, tolerating anything else.

    Args:
        response: Failed response

    Returns:
        Parsed object, or an empty dict when the body is missing, not JSON or not an object
    """
    try:
        body = json.loads(response.text)
    except (ValueError, TypeError, httpx.ResponseNotRead):
        # ValueError covers json.JSONDecodeError and undecodable bytes; TypeError a body
        # that is not text at all
        return {}
    return body if isinstance(body, dict) else {}


def _first_text(body: Dict[str, Any], keys: tuple) -> Optional[str]:
    """
    Returns the first non-empty string value among the given keys.

    Args:
        body: Parsed error body
        keys: Keys to look at, in priority order

    Returns:
        The value, or None
    """
    for key in keys:
        value = body.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _response_url(response: httpx.Response) -> str:
    """
    Returns the address the failed request went to, without its query string.

    Args:
        response: Failed response

    Returns:
        URL, or "the sign-in service" when the response carries no request
    """
    try:
        url = response.request.url
    except RuntimeError:
        # httpx raises RuntimeError when a response was built without a request
        return "the sign-in service"
    return str(url).split("?", 1)[0]


def classify_token_refresh_error(response: httpx.Response) -> TokenRefreshErrorInfo:
    """
    Describes a failed token renewal from the sign-in service's answer.

    Throttling is recognized by its error code first, so an HTTP 400 "slow_down" is not
    mistaken for a rejected token. Without a recognized code: 429 is throttling, 5xx is a
    server failure, and anything else means the refresh token was not accepted.

    Args:
        response: The sign-in service's error response

    Returns:
        TokenRefreshErrorInfo with kind, details and user-facing message

    Examples:
        >>> request = httpx.Request("POST", "https://oidc.eu-west-1.amazonaws.com/token")
        >>> answer = httpx.Response(400, json={"error": "slow_down"}, request=request)
        >>> classify_token_refresh_error(answer).kind
        <RefreshErrorKind.THROTTLED: 'throttled'>
    """
    body = _read_error_body(response)
    error_code = _first_text(body, ("error", "__type", "code"))
    description = _first_text(body, ("error_description", "message", "Message"))
    if description and len(description) > MAX_DESCRIPTION_LENGTH:
        description = description[:MAX_DESCRIPTION_LENGTH] + "..."

    normalized = normalize_error_code(error_code) if error_code else ""
    status_code = response.status_code

    if normalized in THROTTLING_ERROR_CODES or status_code == 429:
        kind = RefreshErrorKind.THROTTLED
    elif normalized in CLIENT_REJECTED_ERROR_CODES:
        kind = RefreshErrorKind.CLIENT_REJECTED
    elif status_code >= 500:
        kind = RefreshErrorKind.SERVER_ERROR
    else:
        kind = RefreshErrorKind.TOKEN_REJECTED

    return TokenRefreshErrorInfo(
        kind=kind,
        status_code=status_code,
        error_code=error_code,
        description=description,
        url=_response_url(response),
        user_message=USER_MESSAGES[kind],
        is_retryable=kind in (RefreshErrorKind.THROTTLED, RefreshErrorKind.SERVER_ERROR),
        suggested_http_code=TOKEN_REFRESH_FAILURE_HTTP_CODE,
    )


class TokenRefreshError(httpx.HTTPStatusError):
    """
    A token renewal failed; carries a classified description of why.

    Subclasses httpx.HTTPStatusError so that code written against the raw error (status
    checks, `except httpx.HTTPStatusError`) keeps working.

    Attributes:
        info: Classified description of the failure
    """

    def __init__(
        self,
        info: TokenRefreshErrorInfo,
        *,
        request: httpx.Request,
        response: httpx.Response,
    ) -> None:
        """
        Initializes the error.

        Args:
            info: Classified description of the failure
            request: Request that was sent to the sign-in service
            response: The sign-in service's error response
        """
        super().__init__(info.technical_details, request=request, response=response)
        self.info = info

    @classmethod
    def from_status_error(cls, error: httpx.HTTPStatusError) -> "TokenRefreshError":
        """
        Classifies a raw HTTP error from a renewal attempt.

        Args:
            error: Error raised by the renewal request

        Returns:
            The same object if it is already classified, otherwise a new TokenRefreshError
        """
        if isinstance(error, cls):
            return error
        return cls(
            classify_token_refresh_error(error.response),
            request=error.request,
            response=error.response,
        )

    def renewed(self) -> "TokenRefreshError":
        """
        Returns a fresh copy for raising again later.

        Raising one exception object repeatedly makes its traceback grow with every raise;
        a remembered failure is re-raised as a copy instead.

        Returns:
            New TokenRefreshError with the same description
        """
        return TokenRefreshError(self.info, request=self.request, response=self.response)
