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
Authentication manager for Kiro API.

Manages the lifecycle of access tokens:
- Loading credentials from .env or JSON file
- Automatic token refresh on expiration
- Thread-safe refresh using asyncio.Lock
- Support for both Kiro Desktop Auth and AWS SSO OIDC (kiro-cli)
"""

import asyncio
import json
import os
import re
import sqlite3
import time
from datetime import datetime, timezone, timedelta
from enum import Enum
from pathlib import Path
from typing import Optional, Tuple

import httpx
from loguru import logger

from kiro.config import (
    TOKEN_REFRESH_THRESHOLD,
    TOKEN_REFRESH_MIN_INTERVAL,
    TOKEN_REFRESH_THROTTLE_RETRY_DELAY,
    SQLITE_READONLY,
    get_kiro_refresh_url,
    get_kiro_api_host,
    get_kiro_q_host,
    get_aws_sso_oidc_url,
)
from kiro.token_refresh_errors import (
    RefreshErrorKind,
    TokenRefreshError,
    classify_token_refresh_error,
)
from kiro.utils import get_machine_fingerprint


# Supported SQLite token keys (searched in priority order)
SQLITE_TOKEN_KEYS = [
    "kirocli:social:token",      # Social login (Google, GitHub, Microsoft, etc.)
    "kirocli:odic:token",        # AWS SSO OIDC (kiro-cli corporate)
    "codewhisperer:odic:token",  # Legacy AWS SSO OIDC
]

# Device registration keys (for AWS SSO OIDC only)
SQLITE_REGISTRATION_KEYS = [
    "kirocli:odic:device-registration",
    "codewhisperer:odic:device-registration",
]


class AuthType(Enum):
    """
    Type of authentication mechanism.
    
    KIRO_DESKTOP: Kiro IDE credentials (default)
        - Uses https://prod.{region}.auth.desktop.kiro.dev/refreshToken
        - JSON body: {"refreshToken": "..."}
    
    AWS_SSO_OIDC: AWS SSO credentials from kiro-cli
        - Uses https://oidc.{region}.amazonaws.com/token
        - Form body: grant_type=refresh_token&client_id=...&client_secret=...&refresh_token=...
        - Requires clientId and clientSecret from credentials file
    """
    KIRO_DESKTOP = "kiro_desktop"
    AWS_SSO_OIDC = "aws_sso_oidc"


class KiroAuthManager:
    """
    Manages the token lifecycle for accessing Kiro API.
    
    Supports:
    - Loading credentials from .env or JSON file
    - Automatic token refresh on expiration
    - Expiration time validation (expiresAt)
    - Saving updated tokens to file
    - Both Kiro Desktop Auth and AWS SSO OIDC (kiro-cli) authentication
    
    Attributes:
        profile_arn: AWS CodeWhisperer profile ARN
        region: AWS region
        api_host: API host for the current region
        q_host: Q API host for the current region
        fingerprint: Unique machine fingerprint
        auth_type: Type of authentication (KIRO_DESKTOP or AWS_SSO_OIDC)
    
    Example:
        >>> # Kiro Desktop Auth (default)
        >>> auth_manager = KiroAuthManager(
        ...     refresh_token="your_refresh_token",
        ...     region="us-east-1"
        ... )
        >>> token = await auth_manager.get_access_token()
        
        >>> # AWS SSO OIDC (kiro-cli) - auto-detected from credentials file
        >>> auth_manager = KiroAuthManager(
        ...     creds_file="~/.aws/sso/cache/your-cache.json"
        ... )
        >>> token = await auth_manager.get_access_token()
    """
    
    def __init__(
        self,
        refresh_token: Optional[str] = None,
        profile_arn: Optional[str] = None,
        region: str = "us-east-1",
        creds_file: Optional[str] = None,
        client_id: Optional[str] = None,
        client_secret: Optional[str] = None,
        sqlite_db: Optional[str] = None,
        api_region: Optional[str] = None,
    ):
        """
        Initializes the authentication manager.
        
        Args:
            refresh_token: Refresh token for obtaining access token
            profile_arn: AWS CodeWhisperer profile ARN
            region: AWS region (default: us-east-1)
            creds_file: Path to JSON file with credentials (optional)
            client_id: OAuth client ID (for AWS SSO OIDC, optional)
            client_secret: OAuth client secret (for AWS SSO OIDC, optional)
            sqlite_db: Path to kiro-cli SQLite database (optional)
                       Default location: ~/.local/share/kiro-cli/data.sqlite3
            api_region: Q API region override (optional, per-account)
                       If not specified, uses auto-detection or falls back to region
        """
        self._refresh_token = refresh_token
        self._profile_arn = profile_arn
        self._region = region
        self._creds_file = creds_file
        self._sqlite_db = sqlite_db
        
        # AWS SSO OIDC specific fields
        self._client_id: Optional[str] = client_id
        self._client_secret: Optional[str] = client_secret
        self._scopes: Optional[list] = None  # OAuth scopes for AWS SSO OIDC
        self._sso_region: Optional[str] = None  # SSO region for OIDC token refresh (may differ from API region)
        
        # Enterprise Kiro IDE specific fields
        self._client_id_hash: Optional[str] = None  # clientIdHash from Enterprise Kiro IDE
        
        # Auto-detected API region from credentials
        # This is separate from SSO region because q.amazonaws.com endpoints
        # only exist in specific regions, while OIDC endpoints exist everywhere
        self._detected_api_region: Optional[str] = None
        
        # Track which SQLite key we loaded credentials from (for saving back to correct location)
        self._sqlite_token_key: Optional[str] = None
        
        self._access_token: Optional[str] = None
        self._expires_at: Optional[datetime] = None
        self._lock = asyncio.Lock()
        
        # Renewal bookkeeping (see TOKEN_REFRESH_MIN_INTERVAL):
        # - when the sign-in service was last contacted (time.monotonic())
        # - how that attempt failed, if it did, so callers within the interval get the same error
        # - the access token issued by the last renewal that a refusal (HTTP 403) triggered;
        #   if Kiro refuses that token too, renewing again will not help
        self._last_refresh_attempt: Optional[float] = None
        self._last_refresh_failure: Optional[TokenRefreshError] = None
        self._token_renewed_after_refusal: Optional[str] = None
        
        # Modification time and size of the credentials file as last read or written by us.
        # The file is shared with Kiro IDE / kiro-cli; a different value means another app
        # renewed the token or signed in again, and its tokens are newer than ours.
        self._creds_file_signature: Optional[Tuple[int, int]] = None
        
        # Auth type will be determined after loading credentials
        self._auth_type: AuthType = AuthType.KIRO_DESKTOP
        
        # Fingerprint for User-Agent
        self._fingerprint = get_machine_fingerprint()
        
        # Load credentials from SQLite if specified (takes priority over JSON)
        if sqlite_db:
            self._load_credentials_from_sqlite(sqlite_db)
        # Load credentials from JSON file if specified
        elif creds_file:
            self._load_credentials_from_file(creds_file)
        
        # Determine auth type based on available credentials
        self._detect_auth_type()
        
        # Determine final API region with priority hierarchy:
        # 1. Explicit api_region parameter (per-account) - HIGHEST
        # 2. KIRO_API_REGION env var (global override)
        # 3. Auto-detected from credentials (SQLite ARN or JSON region)
        # 4. SSO region (fallback)
        # 5. Default region parameter (us-east-1)
        api_region_override = os.getenv("KIRO_API_REGION")
        
        if api_region:
            # Explicit per-account override
            final_api_region = api_region
            logger.info(f"API region: {final_api_region} (from account config)")
        elif api_region_override:
            # Global env var override
            final_api_region = api_region_override
            logger.info(f"API region: {final_api_region} (from KIRO_API_REGION env var)")
        elif self._detected_api_region:
            # Auto-detected from credentials (SQLite profile ARN or JSON region field)
            final_api_region = self._detected_api_region
            logger.info(f"API region: {final_api_region} (auto-detected from credentials)")
        elif self._sso_region:
            # Fallback to SSO region
            final_api_region = self._sso_region
            logger.info(f"API region: {final_api_region} (using SSO region as fallback)")
        else:
            # Final fallback to default region
            final_api_region = region
            logger.info(f"API region: {final_api_region} (using default)")
        
        # Set up URLs with correct regions:
        # - OIDC refresh: uses SSO region (for token refresh)
        # - API/Q hosts: use determined API region (for Q Developer API calls)
        sso_region_for_oidc = self._sso_region or region
        self._refresh_url = get_kiro_refresh_url(sso_region_for_oidc)
        self._api_host = get_kiro_api_host(final_api_region)
        self._q_host = get_kiro_q_host(final_api_region)
        
        # Log initialized endpoints for diagnostics (helps with DNS issues like #58, #132, #133)
        logger.info(
            f"Auth manager initialized: "
            f"sso_region={sso_region_for_oidc}, "
            f"api_region={final_api_region}, "
            f"api_host={self._api_host}, "
            f"q_host={self._q_host}"
        )
    
    def _detect_auth_type(self) -> None:
        """
        Detects authentication type based on available credentials.
        
        AWS SSO OIDC credentials contain clientId and clientSecret.
        Kiro Desktop credentials do not contain these fields.
        """
        if self._client_id and self._client_secret:
            self._auth_type = AuthType.AWS_SSO_OIDC
            logger.info("Detected auth type: AWS SSO OIDC (kiro-cli)")
        else:
            self._auth_type = AuthType.KIRO_DESKTOP
            logger.info("Detected auth type: Kiro Desktop")
    
    def _load_credentials_from_sqlite(self, db_path: str) -> None:
        """
        Loads credentials from kiro-cli SQLite database.
        
        The database contains an auth_kv table with key-value pairs.
        Supports multiple authentication types:
        
        Token keys (searched in priority order):
        - 'kirocli:social:token': Social login (Google, GitHub, etc.)
        - 'kirocli:odic:token': AWS SSO OIDC (kiro-cli corporate)
        - 'codewhisperer:odic:token': Legacy AWS SSO OIDC
        
        Device registration keys (for AWS SSO OIDC only):
        - 'kirocli:odic:device-registration': Client ID and secret
        - 'codewhisperer:odic:device-registration': Legacy format
        
        The method remembers which key was used for loading, so credentials
        can be saved back to the correct location after refresh.
        
        Args:
            db_path: Path to SQLite database file
        """
        try:
            path = Path(db_path).expanduser()
            if not path.exists():
                logger.warning(f"SQLite database not found: {db_path}")
                return
            
            conn = sqlite3.connect(str(path))
            cursor = conn.cursor()
            
            # Try all possible token keys in priority order
            token_row = None
            for key in SQLITE_TOKEN_KEYS:
                cursor.execute("SELECT value FROM auth_kv WHERE key = ?", (key,))
                token_row = cursor.fetchone()
                if token_row:
                    self._sqlite_token_key = key  # Remember which key we loaded from
                    logger.debug(f"Loaded credentials from SQLite key: {key}")
                    break
            
            if token_row:
                token_data = json.loads(token_row[0])
                if token_data:
                    # Load token fields (using snake_case as in Rust struct)
                    if 'access_token' in token_data:
                        self._access_token = token_data['access_token']
                    if 'refresh_token' in token_data:
                        self._refresh_token = token_data['refresh_token']
                    if 'profile_arn' in token_data:
                        self._profile_arn = token_data['profile_arn']
                    if 'region' in token_data:
                        # Store SSO region for OIDC token refresh
                        # Note: API region is determined separately (see __init__ for priority logic)
                        self._sso_region = token_data['region']
                        logger.debug(f"SSO region from SQLite: {self._sso_region}")
                    
                    # Load scopes if available
                    if 'scopes' in token_data:
                        self._scopes = token_data['scopes']
                    
                    # Parse expires_at (RFC3339 format)
                    if 'expires_at' in token_data:
                        try:
                            expires_str = token_data['expires_at']
                            # Handle various ISO 8601 formats
                            if expires_str.endswith('Z'):
                                expires_str = expires_str.replace('Z', '+00:00')
                            # Python 3.10 fromisoformat supports max 6 decimal places (microseconds)
                            # kiro-cli writes nanoseconds (9 digits) — truncate to 6
                            expires_str = re.sub(r'(\.\d{6})\d+', r'\1', expires_str)
                            self._expires_at = datetime.fromisoformat(expires_str)
                        except Exception as e:
                            logger.warning(f"Failed to parse expires_at from SQLite: {e}")
            
            # Load device registration (client_id, client_secret) - try all possible keys
            registration_row = None
            for key in SQLITE_REGISTRATION_KEYS:
                cursor.execute("SELECT value FROM auth_kv WHERE key = ?", (key,))
                registration_row = cursor.fetchone()
                if registration_row:
                    logger.debug(f"Loaded device registration from SQLite key: {key}")
                    break
            
            if registration_row:
                registration_data = json.loads(registration_row[0])
                if registration_data:
                    if 'client_id' in registration_data:
                        self._client_id = registration_data['client_id']
                    if 'client_secret' in registration_data:
                        self._client_secret = registration_data['client_secret']
                    # SSO region from registration (fallback if not in token data)
                    if 'region' in registration_data and not self._sso_region:
                        self._sso_region = registration_data['region']
                        logger.debug(f"SSO region from device-registration: {self._sso_region}")

            # Try to auto-detect API region from profile ARN in state table
            # This is separate from SSO region because q.amazonaws.com endpoints
            # only exist in specific regions (Issue #132, #133)
            try:
                cursor.execute("SELECT value FROM state WHERE key = 'api.codewhisperer.profile'")
                profile_row = cursor.fetchone()
                if profile_row:
                    profile_data = json.loads(profile_row[0])
                    arn = profile_data.get("arn", "")
                    if arn:
                        if not self._profile_arn:
                            self._profile_arn = arn
                            logger.debug(f"Profile ARN from state table: {self._profile_arn}")
                        # ARN format: arn:aws:codewhisperer:REGION:account:profile/id
                        # Extract region from 4th component (index 3)
                        parts = arn.split(":")
                        if len(parts) >= 4 and parts[3]:
                            # Validate region format (e.g., us-east-1, eu-central-1)
                            if re.match(r'^[a-z]+-[a-z]+-\d+$', parts[3]):
                                self._detected_api_region = parts[3]
                                logger.info(f"API region auto-detected from profile ARN: {parts[3]}")
                            else:
                                logger.debug(f"Invalid region format in ARN: {parts[3]}")
            except sqlite3.Error as e:
                logger.debug(f"Failed to read state table from SQLite: {e}")
            except json.JSONDecodeError as e:
                logger.debug(f"Failed to parse profile data from state table: {e}")
            except Exception as e:
                logger.debug(f"Failed to auto-detect API region from profile ARN: {e}")

            conn.close()
            logger.info(f"Credentials loaded from SQLite database: {db_path}")
            
        except sqlite3.Error as e:
            logger.error(f"SQLite error loading credentials: {e}")
        except json.JSONDecodeError as e:
            logger.error(f"JSON decode error in SQLite data: {e}")
        except Exception as e:
            logger.error(f"Error loading credentials from SQLite: {e}")
    
    def _load_credentials_from_file(self, file_path: str) -> None:
        """
        Loads credentials from a JSON file.
        
        Supported JSON fields (Kiro Desktop):
        - refreshToken: Refresh token
        - accessToken: Access token (if already available)
        - profileArn: Profile ARN
        - region: AWS region
        - expiresAt: Token expiration time (ISO 8601)
        
        Additional fields for AWS SSO OIDC (kiro-cli):
        - clientId: OAuth client ID
        - clientSecret: OAuth client secret
        
        For Enterprise Kiro IDE:
        - clientIdHash: Hash of client ID (Enterprise Kiro IDE)
        - When clientIdHash is present, automatically loads clientId and clientSecret
          from ~/.aws/sso/cache/{clientIdHash}.json (device registration file)
        
        Args:
            file_path: Path to JSON file
        """
        try:
            path = Path(file_path).expanduser()
            if not path.exists():
                logger.warning(f"Credentials file not found: {file_path}")
                return
            
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Load common data from file
            if 'refreshToken' in data:
                self._refresh_token = data['refreshToken']
            if 'accessToken' in data:
                self._access_token = data['accessToken']
            if 'profileArn' in data:
                self._profile_arn = data['profileArn']
            if 'region' in data:
                # Store as SSO region for OIDC token refresh
                self._sso_region = data['region']
                # Also use as detected API region (can be overridden by KIRO_API_REGION env var)
                self._detected_api_region = data['region']
                logger.debug(f"Region from JSON credentials: {data['region']}")
            
            # Load clientIdHash and device registration for Enterprise Kiro IDE
            if 'clientIdHash' in data:
                self._client_id_hash = data['clientIdHash']
                self._load_enterprise_device_registration(self._client_id_hash)
            
            # Load AWS SSO OIDC specific fields (if directly in credentials file)
            if 'clientId' in data:
                self._client_id = data['clientId']
            if 'clientSecret' in data:
                self._client_secret = data['clientSecret']
            
            # Parse expiresAt
            if 'expiresAt' in data:
                try:
                    expires_str = data['expiresAt']
                    # Support for different date formats
                    if expires_str.endswith('Z'):
                        self._expires_at = datetime.fromisoformat(expires_str.replace('Z', '+00:00'))
                    else:
                        self._expires_at = datetime.fromisoformat(expires_str)
                except Exception as e:
                    logger.warning(f"Failed to parse expiresAt: {e}")
            
            self._creds_file_signature = self._read_file_signature(path)
            logger.info(f"Credentials loaded from {file_path}")
            
        except Exception as e:
            logger.error(f"Error loading credentials from file: {e}")
    
    def _load_enterprise_device_registration(self, client_id_hash: str) -> None:
        """
        Loads clientId and clientSecret from Enterprise Kiro IDE device registration file.
        
        Enterprise Kiro IDE uses AWS SSO OIDC authentication. Device registration is stored at:
        ~/.aws/sso/cache/{clientIdHash}.json
        
        Args:
            client_id_hash: Client ID hash used to locate the device registration file
        """
        try:
            device_reg_path = Path.home() / ".aws" / "sso" / "cache" / f"{client_id_hash}.json"
            
            if not device_reg_path.exists():
                logger.warning(f"Enterprise device registration file not found: {device_reg_path}")
                return
            
            with open(device_reg_path, 'r', encoding='utf-8') as f:
                device_data = json.load(f)
            
            if 'clientId' in device_data:
                self._client_id = device_data['clientId']
            
            if 'clientSecret' in device_data:
                self._client_secret = device_data['clientSecret']
            
            logger.info(f"Enterprise device registration loaded from {device_reg_path}")
            
        except Exception as e:
            logger.error(f"Error loading enterprise device registration: {e}")
    
    @staticmethod
    def _read_file_signature(path: Path) -> Optional[Tuple[int, int]]:
        """
        Returns the modification time and size of a file, to notice changes cheaply.
        
        Args:
            path: File to look at
        
        Returns:
            (modification time in nanoseconds, size in bytes), or None if the file cannot be read
        """
        try:
            stat = path.stat()
        except OSError:
            return None
        return (stat.st_mtime_ns, stat.st_size)
    
    def _reload_credentials_file_if_changed(self) -> bool:
        """
        Rereads the credentials file if another app has changed it since we last read or wrote it.
        
        The file (e.g. ~/.aws/sso/cache/kiro-auth-token.json) is shared with Kiro IDE and
        kiro-cli. When one of them renews the token or the user signs in again, the file holds
        the newest tokens, and with single-use refresh tokens the copy in our memory may
        already be void. The AWS SDK reads this file before every use for the same reason.
        Renewing from our stale copy, or writing it back, would undo the other app's sign-in.
        
        Only applies when the file is the credentials store (SQLite takes priority when set).
        
        Returns:
            True if the file was changed and has been reread
        """
        if not self._creds_file or self._sqlite_db:
            return False
        
        path = Path(self._creds_file).expanduser()
        signature = self._read_file_signature(path)
        if signature is None or signature == self._creds_file_signature:
            return False
        
        previous_refresh_token = self._refresh_token
        self._load_credentials_from_file(self._creds_file)
        if self._creds_file_signature != signature:
            # The load failed (e.g. the other app was halfway through writing). Keep what we
            # have; the next call looks again.
            return False
        
        if self._refresh_token != previous_refresh_token:
            logger.info(
                f"Credentials file {self._creds_file} was updated by another app (Kiro IDE "
                f"renewed the token or you signed in again); using the tokens from it"
            )
        else:
            logger.debug(f"Credentials file {self._creds_file} changed on disk; reread it")
        return True
    
    @staticmethod
    def _format_expires_at(expires_at: datetime) -> str:
        """
        Formats an expiry time the way Kiro IDE and the AWS SDK write it in the token file.
        
        Args:
            expires_at: Expiry time (timezone-aware)
        
        Returns:
            UTC time with milliseconds and a "Z" suffix, e.g. "2026-12-15T08:38:33.556Z"
        """
        utc = expires_at.astimezone(timezone.utc)
        return utc.isoformat(timespec="milliseconds").replace("+00:00", "Z")
    
    def _save_credentials_to_file(self, profile_arn: Optional[str] = None) -> None:
        """
        Writes renewed tokens back to the shared credentials file.
        
        Like the AWS SDK, only the fields the sign-in service returned are written; every
        other field is left as the file's owner (Kiro IDE, kiro-cli) wrote it. In particular
        the gateway's own PROFILE_ARN setting is never copied into the file: Kiro IDE keeps
        its own profile choice, and a profile written here would leak into it.
        
        Args:
            profile_arn: Profile ARN returned by the renewal itself (Kiro Desktop Auth returns
                         one); None leaves the file's profileArn untouched
        """
        if not self._creds_file:
            return
        
        try:
            path = Path(self._creds_file).expanduser()
            
            # Read existing data
            existing_data = {}
            if path.exists():
                with open(path, 'r', encoding='utf-8') as f:
                    existing_data = json.load(f)
            
            # Update only what the renewal produced
            existing_data['accessToken'] = self._access_token
            existing_data['refreshToken'] = self._refresh_token
            if self._expires_at:
                existing_data['expiresAt'] = self._format_expires_at(self._expires_at)
            if profile_arn:
                existing_data['profileArn'] = profile_arn
            
            # Save
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(existing_data, f, indent=2, ensure_ascii=False)
            
            # Our own write is not a change by another app
            self._creds_file_signature = self._read_file_signature(path)
            logger.debug(f"Credentials saved to {self._creds_file}")
            
        except Exception as e:
            logger.error(f"Error saving credentials: {e}")
    
    def _save_credentials_to_sqlite(self) -> None:
        """
        Saves updated credentials back to SQLite database.
        
        Strategy: Read-Merge-Write (Issue #131 fix)
        1. Read existing JSON from SQLite
        2. Merge only updated fields (access_token, refresh_token, expires_at)
        3. Preserve all unknown fields (startUrl, provider, registrationExpiresAt, etc.)
        4. Write back merged JSON
        
        This ensures compatibility with kiro-cli and future schema changes.
        Unknown fields from kiro-cli are preserved, preventing data loss.
        
        Respects SQLITE_READONLY flag - when enabled, skips write-back entirely.
        """
        if not self._sqlite_db:
            return
        
        # Check read-only mode
        if SQLITE_READONLY:
            logger.debug("SQLite write-back disabled (SQLITE_READONLY=true)")
            return
        
        try:
            path = Path(self._sqlite_db).expanduser()
            if not path.exists():
                logger.warning(f"SQLite database not found for writing: {self._sqlite_db}")
                return
            
            # Use timeout to avoid blocking if database is locked
            conn = sqlite3.connect(str(path), timeout=5.0)
            cursor = conn.cursor()
            
            # Try to save to the known key first (if we have it)
            if self._sqlite_token_key:
                if self._try_save_to_key(cursor, self._sqlite_token_key):
                    conn.commit()
                    conn.close()
                    logger.debug(f"Credentials saved to SQLite key: {self._sqlite_token_key} (merged)")
                    return
                else:
                    logger.warning(f"Failed to save to primary key: {self._sqlite_token_key}, trying fallback")
            
            # Fallback: try all keys (for edge cases where source key is unknown or deleted)
            for key in SQLITE_TOKEN_KEYS:
                if self._try_save_to_key(cursor, key):
                    conn.commit()
                    conn.close()
                    logger.debug(f"Credentials saved to SQLite key: {key} (fallback, merged)")
                    return
            
            # If we get here, no keys were updated
            conn.close()
            logger.warning(f"Failed to save credentials to SQLite: no matching keys found")
            
        except sqlite3.Error as e:
            logger.error(f"SQLite error saving credentials: {e}")
        except Exception as e:
            logger.error(f"Error saving credentials to SQLite: {e}")
    
    def _try_save_to_key(self, cursor: sqlite3.Cursor, key: str) -> bool:
        """
        Attempts to save credentials to a specific SQLite key using read-merge-write.
        
        Args:
            cursor: SQLite cursor
            key: SQLite key to save to
        
        Returns:
            True if save was successful, False otherwise
        """
        try:
            # Read existing data
            cursor.execute("SELECT value FROM auth_kv WHERE key = ?", (key,))
            row = cursor.fetchone()
            
            if not row:
                return False
            
            # Parse existing JSON
            try:
                existing_data = json.loads(row[0])
            except json.JSONDecodeError as e:
                logger.warning(f"Failed to parse JSON for key {key}, skipping: {e}")
                return False
            
            # Merge: update ONLY our fields, preserve EVERYTHING else
            existing_data["access_token"] = self._access_token
            existing_data["refresh_token"] = self._refresh_token
            existing_data["expires_at"] = self._expires_at.isoformat() if self._expires_at else None
            existing_data["region"] = self._sso_region or self._region
            
            # Update scopes if we have them
            if self._scopes:
                existing_data["scopes"] = self._scopes
            
            token_json = json.dumps(existing_data)
            
            # Write back merged data
            cursor.execute(
                "UPDATE auth_kv SET value = ? WHERE key = ?",
                (token_json, key)
            )
            
            return cursor.rowcount > 0
            
        except Exception as e:
            logger.debug(f"Failed to save to key {key}: {e}")
            return False
    
    def is_token_expiring_soon(self) -> bool:
        """
        Checks if the token is expiring soon.
        
        Returns:
            True if the token expires within TOKEN_REFRESH_THRESHOLD seconds
            or if expiration time information is not available
        """
        if not self._expires_at:
            return True  # If no expiration info available, assume refresh is needed
        
        now = datetime.now(timezone.utc)
        threshold = now.timestamp() + TOKEN_REFRESH_THRESHOLD
        
        return self._expires_at.timestamp() <= threshold
    
    def is_token_expired(self) -> bool:
        """
        Checks if the token is actually expired (not just expiring soon).
        
        This is used for graceful degradation when refresh fails but
        the access token might still be valid for a short time.
        
        Returns:
            True if the token has already expired or if expiration time
            information is not available
        """
        if not self._expires_at:
            return True  # If no expiration info available, assume expired
        
        now = datetime.now(timezone.utc)
        return now >= self._expires_at
    
    async def _refresh_token_request(self) -> None:
        """
        Performs a token refresh request.
        
        Routes to appropriate refresh method based on auth type:
        - KIRO_DESKTOP: Uses Kiro Desktop Auth endpoint
        - AWS_SSO_OIDC: Uses AWS SSO OIDC endpoint
        
        A renewal the sign-in service throttles ("slow_down", HTTP 429) is tried once more
        after TOKEN_REFRESH_THROTTLE_RETRY_DELAY seconds. Every failure is raised as a
        classified TokenRefreshError and remembered for callers within
        TOKEN_REFRESH_MIN_INTERVAL.
        
        Raises:
            ValueError: If refresh token is not set or response doesn't contain accessToken
            TokenRefreshError: If the sign-in service refused the renewal
            httpx.HTTPError: On other HTTP request errors (network failures)
        """
        # Forget the previous outcome: only this attempt's failure may be repeated to callers
        self._last_refresh_failure = None
        try:
            await self._attempt_token_renewal()
        except httpx.HTTPStatusError as e:
            failure = TokenRefreshError.from_status_error(e)
            if failure.info.kind != RefreshErrorKind.THROTTLED:
                self._last_refresh_failure = failure
                raise failure from e
            
            logger.warning(
                f"Kiro's sign-in service is throttling token renewal ({failure.info.technical_details}); "
                f"trying once more in {TOKEN_REFRESH_THROTTLE_RETRY_DELAY:g}s"
            )
            await asyncio.sleep(TOKEN_REFRESH_THROTTLE_RETRY_DELAY)
            try:
                await self._attempt_token_renewal()
            except httpx.HTTPStatusError as retry_error:
                retry_failure = TokenRefreshError.from_status_error(retry_error)
                self._last_refresh_failure = retry_failure
                raise retry_failure from retry_error
        
        self._last_refresh_failure = None
    
    async def _attempt_token_renewal(self) -> None:
        """
        Contacts the sign-in service once, using the method for the auth type.
        
        Raises:
            ValueError: If refresh token is not set or response doesn't contain accessToken
            httpx.HTTPError: On HTTP request error
        """
        self._last_refresh_attempt = time.monotonic()
        if self._auth_type == AuthType.AWS_SSO_OIDC:
            await self._refresh_token_aws_sso_oidc()
        else:
            await self._refresh_token_kiro_desktop()
    
    def _refresh_attempted_recently(self) -> bool:
        """
        Checks whether the sign-in service was contacted within TOKEN_REFRESH_MIN_INTERVAL.
        
        Returns:
            True if a renewal was attempted less than TOKEN_REFRESH_MIN_INTERVAL seconds ago
        """
        if self._last_refresh_attempt is None:
            return False
        return time.monotonic() - self._last_refresh_attempt < TOKEN_REFRESH_MIN_INTERVAL
    
    async def _refresh_token_kiro_desktop(self) -> None:
        """
        Refreshes token using Kiro Desktop Auth endpoint.
        
        Endpoint: https://prod.{region}.auth.desktop.kiro.dev/refreshToken
        Method: POST
        Content-Type: application/json
        Body: {"refreshToken": "..."}
        
        Raises:
            ValueError: If refresh token is not set or response doesn't contain accessToken
            httpx.HTTPError: On HTTP request error
        """
        if not self._refresh_token:
            raise ValueError("Refresh token is not set")
        
        logger.info("Refreshing Kiro token via Kiro Desktop Auth...")
        
        payload = {'refreshToken': self._refresh_token}
        headers = {
            "Content-Type": "application/json",
            "User-Agent": f"KiroIDE-0.7.45-{self._fingerprint}",
        }
        
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.post(self._refresh_url, json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()
        
        new_access_token = data.get("accessToken")
        new_refresh_token = data.get("refreshToken")
        expires_in = data.get("expiresIn", 3600)
        new_profile_arn = data.get("profileArn")
        
        if not new_access_token:
            raise ValueError(f"Response does not contain accessToken: {data}")
        
        # Update data
        self._access_token = new_access_token
        if new_refresh_token:
            self._refresh_token = new_refresh_token
        if new_profile_arn:
            self._profile_arn = new_profile_arn
        
        # Calculate expiration time with buffer (minus 60 seconds)
        self._expires_at = datetime.now(timezone.utc).replace(microsecond=0)
        self._expires_at = datetime.fromtimestamp(
            self._expires_at.timestamp() + expires_in - 60,
            tz=timezone.utc
        )
        
        logger.info(f"Token refreshed via Kiro Desktop Auth, expires: {self._expires_at.isoformat()}")
        
        # Save to file or SQLite depending on configuration
        if self._sqlite_db:
            self._save_credentials_to_sqlite()
        else:
            self._save_credentials_to_file(profile_arn=new_profile_arn)
    
    async def _refresh_token_aws_sso_oidc(self) -> None:
        """
        Refreshes token using AWS SSO OIDC endpoint.
        
        Used by kiro-cli which authenticates via AWS IAM Identity Center.
        
        Strategy: Try with current in-memory token first. If it fails with 400
        (invalid_request / invalid_grant - token was invalidated by kiro-cli
        re-login, or rotated by another client such as Kiro Desktop), reload
        credentials from whichever store we were configured with - SQLite or the
        JSON credentials file - and retry once.

        Reloading matters because IAM Identity Center refresh tokens are single
        use: every successful refresh issues a new one and voids the previous.
        Whichever process refreshes first leaves every other holder with a token
        the endpoint no longer recognises. The current one is already on disk, so
        rereading is enough - no restart, no re-login.

        This approach handles both scenarios:
        1. Container successfully refreshed token (uses in-memory token)
        2. Another client invalidated the token (reloads from disk on failure)
        
        Endpoint: https://oidc.{region}.amazonaws.com/token
        Method: POST
        Content-Type: application/x-www-form-urlencoded
        Body: grant_type=refresh_token&client_id=...&client_secret=...&refresh_token=...
        
        Raises:
            ValueError: If required credentials are not set
            httpx.HTTPError: On HTTP request error
        """
        try:
            await self._do_aws_sso_oidc_refresh()
        except httpx.HTTPStatusError as e:
            # A throttled renewal ("slow_down", also sent as HTTP 400) says nothing about the
            # token. Rereading the store would only add a second request to a busy service.
            if classify_token_refresh_error(e.response).kind == RefreshErrorKind.THROTTLED:
                raise
            # 400 = invalid_request, likely stale token after kiro-cli re-login
            if e.response.status_code == 400 and self._sqlite_db:
                logger.warning("Token refresh failed with 400, reloading credentials from SQLite and retrying...")
                self._load_credentials_from_sqlite(self._sqlite_db)
                await self._do_aws_sso_oidc_refresh()
            elif e.response.status_code == 400 and self._creds_file:
                rejected_token = self._refresh_token
                logger.warning(
                    f"Token refresh failed with 400, reloading credentials from "
                    f"{self._creds_file} and retrying..."
                )
                self._load_credentials_from_file(self._creds_file)
                if self._refresh_token == rejected_token:
                    # Disk holds the same token the endpoint just rejected, so a
                    # retry would fail identically. Nothing here can recover it.
                    logger.error(
                        f"Credentials file {self._creds_file} still holds the refresh token that "
                        f"was just rejected - sign in again in Kiro to issue a new one."
                    )
                    raise
                await self._do_aws_sso_oidc_refresh()
            else:
                raise
    
    async def _do_aws_sso_oidc_refresh(self) -> None:
        """
        Performs the actual AWS SSO OIDC token refresh.
        
        This is the internal implementation called by _refresh_token_aws_sso_oidc().
        It performs a single refresh attempt with current in-memory credentials.
        
        Uses AWS SSO OIDC CreateToken API format:
        - Content-Type: application/json (not form-urlencoded)
        - Parameter names: camelCase (clientId, not client_id)
        - Payload: JSON object
        
        Raises:
            ValueError: If required credentials are not set
            httpx.HTTPStatusError: On HTTP error (including 400 for invalid token)
        """
        if not self._refresh_token:
            raise ValueError("Refresh token is not set")
        if not self._client_id:
            raise ValueError("Client ID is not set (required for AWS SSO OIDC)")
        if not self._client_secret:
            raise ValueError("Client secret is not set (required for AWS SSO OIDC)")
        
        logger.info("Refreshing Kiro token via AWS SSO OIDC...")
        
        # AWS SSO OIDC CreateToken API uses JSON with camelCase parameters
        # Use SSO region for OIDC endpoint (may differ from API region)
        sso_region = self._sso_region or self._region
        url = get_aws_sso_oidc_url(sso_region)
        
        # IMPORTANT: AWS SSO OIDC CreateToken API requires:
        # 1. JSON payload (not form-urlencoded)
        # 2. camelCase parameter names (clientId, not client_id)
        payload = {
            "grantType": "refresh_token",
            "clientId": self._client_id,
            "clientSecret": self._client_secret,
            "refreshToken": self._refresh_token,
        }
        
        headers = {
            "Content-Type": "application/json",
        }
        
        # Log request details (without secrets) for debugging
        logger.debug(f"AWS SSO OIDC refresh request: url={url}, sso_region={sso_region}, "
                     f"api_region={self._region}, client_id={self._client_id[:8]}...")
        
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.post(url, json=payload, headers=headers)
            
            # Log response details for debugging (especially on errors)
            if response.status_code != 200:
                error_body = response.text
                logger.error(f"AWS SSO OIDC refresh failed: status={response.status_code}, "
                             f"body={error_body}")
                # Try to parse AWS error for more details
                try:
                    error_json = response.json()
                    error_code = error_json.get("error", "unknown")
                    error_desc = error_json.get("error_description", "no description")
                    logger.error(f"AWS SSO OIDC error details: error={error_code}, "
                                 f"description={error_desc}")
                except Exception:
                    pass  # Body wasn't JSON, already logged as text
                response.raise_for_status()
            
            result = response.json()
        
        # AWS SSO OIDC CreateToken API returns camelCase fields
        new_access_token = result.get("accessToken")
        new_refresh_token = result.get("refreshToken")
        expires_in = result.get("expiresIn", 3600)
        
        if not new_access_token:
            raise ValueError(f"AWS SSO OIDC response does not contain accessToken: {result}")
        
        # Update data
        self._access_token = new_access_token
        if new_refresh_token:
            self._refresh_token = new_refresh_token
        
        # Calculate expiration time with buffer (minus 60 seconds)
        self._expires_at = datetime.now(timezone.utc) + timedelta(seconds=expires_in - 60)
        
        logger.info(f"Token refreshed via AWS SSO OIDC, expires: {self._expires_at.isoformat()}")
        
        # Save to file or SQLite depending on configuration
        if self._sqlite_db:
            self._save_credentials_to_sqlite()
        else:
            self._save_credentials_to_file()
    
    async def get_access_token(self) -> str:
        """
        Returns a valid access_token, refreshing it if necessary.
        
        Thread-safe method using asyncio.Lock.
        Automatically refreshes the token if it has expired or is about to expire.
        
        Shared stores are read first: a credentials file changed by Kiro IDE or kiro-cli is
        reread on every call (cheap check of its modification time), and the kiro-cli
        database is reread before a renewal.
        
        Renewal follows the AWS SDK's SSO token provider:
        - the sign-in service is contacted at most once per TOKEN_REFRESH_MIN_INTERVAL;
          within that interval the current token is used while it is valid, and an expired
          one gets the error of the attempt that was just made
        - if a renewal fails temporarily (throttling, server error), the current token is
          used until it actually expires
        
        For SQLite mode (kiro-cli): implements graceful degradation when refresh fails.
        If kiro-cli has been running and refreshing tokens in memory (without persisting
        to SQLite), the refresh_token in SQLite becomes stale. In this case, we fall back
        to using the access_token directly until it actually expires.
        
        Returns:
            Valid access token
        
        Raises:
            ValueError: If unable to obtain access token
            TokenRefreshError: If the sign-in service refused the renewal
        """
        async with self._lock:
            # Another app may have renewed the token or signed in again
            self._reload_credentials_file_if_changed()
            
            # Token is valid and not expiring soon - just return it
            if self._access_token and not self.is_token_expiring_soon():
                return self._access_token
            
            # SQLite mode: reload credentials first, kiro-cli might have updated them
            if self._sqlite_db and self.is_token_expiring_soon():
                logger.debug("SQLite mode: reloading credentials before refresh attempt")
                self._load_credentials_from_sqlite(self._sqlite_db)
                # Check if reloaded token is now valid
                if self._access_token and not self.is_token_expiring_soon():
                    logger.debug("SQLite reload provided fresh token, no refresh needed")
                    return self._access_token
            
            # The sign-in service was contacted moments ago: do not ask again yet
            if self._refresh_attempted_recently():
                if self._access_token and not self.is_token_expired():
                    logger.debug(
                        f"Token renewal was attempted less than {TOKEN_REFRESH_MIN_INTERVAL:g}s ago; "
                        f"using the current token, valid until {self._expires_at.isoformat()}"
                    )
                    return self._access_token
                if self._last_refresh_failure is not None:
                    logger.warning(
                        f"Access token has expired and the renewal attempted less than "
                        f"{TOKEN_REFRESH_MIN_INTERVAL:g}s ago failed "
                        f"({self._last_refresh_failure.info.technical_details}); "
                        f"not contacting the sign-in service again yet"
                    )
                    raise self._last_refresh_failure.renewed()
            
            # Try to refresh the token
            try:
                await self._refresh_token_request()
            except httpx.HTTPStatusError as e:
                failure = TokenRefreshError.from_status_error(e)
                
                # Temporary failure (throttling, server error): like the AWS SDK, keep using
                # the current token while it is still valid instead of failing the request
                if failure.info.is_retryable and self._access_token and not self.is_token_expired():
                    logger.warning(
                        f"Could not renew the access token ({failure.info.technical_details}); "
                        f"using the current one, valid until {self._expires_at.isoformat()}"
                    )
                    return self._access_token
                
                # Graceful degradation for SQLite mode when refresh fails twice
                # This happens when kiro-cli refreshed tokens in memory without persisting
                if e.response.status_code == 400 and self._sqlite_db and not failure.info.is_retryable:
                    logger.warning(
                        "Token refresh failed with 400 after SQLite reload. "
                        "This may happen if kiro-cli refreshed tokens in memory without persisting."
                    )
                    # Check if access_token is still usable
                    if self._access_token and not self.is_token_expired():
                        logger.warning(
                            "Using existing access_token until it expires. "
                            "Run 'kiro-cli login' when convenient to refresh credentials."
                        )
                        return self._access_token
                    else:
                        raise ValueError(
                            "Token expired and refresh failed. "
                            "Please run 'kiro-cli login' to refresh your credentials."
                        )
                # Non-SQLite mode or non-400 error - propagate the exception
                raise
            except Exception:
                # For any other exception, propagate it
                raise
            
            if not self._access_token:
                raise ValueError("Failed to obtain access token")
            
            return self._access_token
    
    async def refresh_after_rejection(self, rejected_token: str) -> Optional[str]:
        """
        Finds a token worth retrying with after Kiro refused one (HTTP 403).
        
        A refusal is not always cured by a new token: Kiro also refuses valid tokens, for
        example when the profile in the request is no longer available to the account. So
        the token is renewed at most once per refusal chain, and not at all when a newer
        token is already at hand:
        1. Shared store first: if Kiro IDE / kiro-cli has written a newer token (or the user
           signed in again), use that one. Renewing our stale copy instead would void theirs.
        2. If another request has already replaced the refused token, use the current one.
        3. If the refused token is the one a previous refusal made us renew, renewing again
           will not help.
        4. If the sign-in service was contacted less than TOKEN_REFRESH_MIN_INTERVAL ago,
           do not contact it again.
        5. Otherwise renew once.
        
        Args:
            rejected_token: The access token Kiro refused
        
        Returns:
            A different access token to retry with, or None when retrying cannot help (the
            caller should then report Kiro's answer)
        
        Raises:
            TokenRefreshError: If the sign-in service refused the renewal
            ValueError: If credentials needed for the renewal are missing
        """
        async with self._lock:
            if self._sqlite_db:
                self._load_credentials_from_sqlite(self._sqlite_db)
            else:
                self._reload_credentials_file_if_changed()
            
            if self._access_token and self._access_token != rejected_token:
                logger.info(
                    "Kiro refused an access token that has since been replaced; "
                    "retrying with the current one"
                )
                return self._access_token
            
            if rejected_token == self._token_renewed_after_refusal:
                logger.warning(
                    "Kiro refused the access token that was renewed after its previous refusal; "
                    "renewing again would not help"
                )
                return None
            
            if self._refresh_attempted_recently():
                logger.warning(
                    f"Kiro refused an access token that was renewed less than "
                    f"{TOKEN_REFRESH_MIN_INTERVAL:g}s ago; not renewing it again yet"
                )
                return None
            
            logger.info("Renewing the access token once because Kiro refused it")
            await self._refresh_token_request()
            self._token_renewed_after_refusal = self._access_token
            
            if not self._access_token or self._access_token == rejected_token:
                return None
            return self._access_token
    
    async def force_refresh(self) -> str:
        """
        Renews the token unconditionally.
        
        Not used for Kiro's refusals (HTTP 403): those go through refresh_after_rejection(),
        which avoids renewals that cannot help.
        
        Returns:
            New access token
        """
        async with self._lock:
            await self._refresh_token_request()
            return self._access_token
    
    @property
    def profile_arn(self) -> Optional[str]:
        """AWS CodeWhisperer profile ARN."""
        return self._profile_arn
    
    @property
    def region(self) -> str:
        """AWS region."""
        return self._region
    
    @property
    def api_host(self) -> str:
        """API host for the current region."""
        return self._api_host
    
    @property
    def q_host(self) -> str:
        """Q API host for the current region."""
        return self._q_host
    
    @property
    def fingerprint(self) -> str:
        """Unique machine fingerprint."""
        return self._fingerprint
    
    @property
    def auth_type(self) -> AuthType:
        """Authentication type (KIRO_DESKTOP or AWS_SSO_OIDC)."""
        return self._auth_type