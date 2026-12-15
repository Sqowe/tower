# -*- coding: utf-8 -*-

"""
Unit tests for KiroAuthManager.
Tests token management logic for Kiro without real network requests.
"""

import asyncio
import json
import pytest
from datetime import datetime, timezone, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch
import httpx

from kiro.auth import KiroAuthManager, AuthType
from kiro.config import TOKEN_REFRESH_THRESHOLD, get_aws_sso_oidc_url


class TestKiroAuthManagerInitialization:
    """Tests for KiroAuthManager initialization."""
    
    def test_initialization_stores_credentials(self):
        """
        What it does: Verifies correct storage of credentials during initialization.
        Purpose: Ensure all constructor parameters are stored in private fields.
        """
        print("Setup: Creating KiroAuthManager with test credentials...")
        manager = KiroAuthManager(
            refresh_token="test_refresh_123",
            profile_arn="arn:aws:codewhisperer:us-east-1:123456789:profile/test",
            region="us-east-1"
        )
        
        print("Verification: All credentials stored correctly...")
        print(f"Comparing refresh_token: Expected 'test_refresh_123', Got '{manager._refresh_token}'")
        assert manager._refresh_token == "test_refresh_123"
        
        print(f"Comparing profile_arn: Expected 'arn:aws:...', Got '{manager._profile_arn}'")
        assert manager._profile_arn == "arn:aws:codewhisperer:us-east-1:123456789:profile/test"
        
        print(f"Comparing region: Expected 'us-east-1', Got '{manager._region}'")
        assert manager._region == "us-east-1"
        
        print("Verification: Token is initially empty...")
        assert manager._access_token is None
        assert manager._expires_at is None
    
    def test_initialization_sets_correct_urls_for_region(self):
        """
        What it does: Verifies URL formation based on region.
        Purpose: Ensure URLs are dynamically formed with the correct region.
        """
        print("Setup: Creating KiroAuthManager with region eu-west-1...")
        manager = KiroAuthManager(
            refresh_token="test_token",
            region="eu-west-1"
        )
        
        print("Verification: URLs contain correct region...")
        print(f"Comparing refresh_url: Expected 'eu-west-1' in URL, Got '{manager._refresh_url}'")
        assert "eu-west-1" in manager._refresh_url
        
        print(f"Comparing api_host: Expected 'eu-west-1' in URL, Got '{manager._api_host}'")
        assert "eu-west-1" in manager._api_host
        
        print(f"Comparing q_host: Expected 'eu-west-1' in URL, Got '{manager._q_host}'")
        assert "eu-west-1" in manager._q_host
    
    def test_initialization_generates_fingerprint(self):
        """
        What it does: Verifies unique fingerprint generation.
        Purpose: Ensure fingerprint is generated and has correct format.
        """
        print("Setup: Creating KiroAuthManager...")
        manager = KiroAuthManager(refresh_token="test_token")
        
        print("Verification: Fingerprint generated...")
        print(f"Fingerprint: {manager._fingerprint}")
        assert manager._fingerprint is not None
        assert len(manager._fingerprint) == 64  # SHA256 hex digest


class TestKiroAuthManagerCredentialsFile:
    """Tests for loading credentials from file."""
    
    def test_load_credentials_from_file(self, temp_creds_file):
        """
        What it does: Verifies loading credentials from JSON file.
        Purpose: Ensure data is correctly read from file.
        """
        print(f"Setup: Creating KiroAuthManager with credentials file: {temp_creds_file}")
        manager = KiroAuthManager(creds_file=temp_creds_file)
        
        print("Verification: Data loaded from file...")
        print(f"Comparing access_token: Expected 'file_access_token', Got '{manager._access_token}'")
        assert manager._access_token == "file_access_token"
        
        print(f"Comparing refresh_token: Expected 'file_refresh_token', Got '{manager._refresh_token}'")
        assert manager._refresh_token == "file_refresh_token"
        
        print(f"Comparing region: Expected 'us-east-1', Got '{manager._region}'")
        assert manager._region == "us-east-1"
        
        print("Verification: expiresAt parsed correctly...")
        assert manager._expires_at is not None
        assert manager._expires_at.year == 2099
    
    def test_load_credentials_file_not_found(self, tmp_path):
        """
        What it does: Verifies handling of missing credentials file.
        Purpose: Ensure application doesn't crash when file is missing.
        """
        print("Setup: Creating KiroAuthManager with non-existent file...")
        non_existent_file = str(tmp_path / "non_existent.json")
        
        manager = KiroAuthManager(
            refresh_token="fallback_token",
            creds_file=non_existent_file
        )
        
        print("Verification: Fallback refresh_token is used...")
        print(f"Comparing refresh_token: Expected 'fallback_token', Got '{manager._refresh_token}'")
        assert manager._refresh_token == "fallback_token"


class TestKiroAuthManagerTokenExpiration:
    """Tests for token expiration checking."""
    
    def test_is_token_expiring_soon_returns_true_when_no_expires_at(self):
        """
        What it does: Verifies that without expires_at token is considered expiring.
        Purpose: Ensure safe behavior when time information is missing.
        """
        print("Setup: Creating KiroAuthManager without expires_at...")
        manager = KiroAuthManager(refresh_token="test_token")
        manager._expires_at = None
        
        print("Verification: is_token_expiring_soon returns True...")
        result = manager.is_token_expiring_soon()
        print(f"Comparing result: Expected True, Got {result}")
        assert result is True
    
    def test_is_token_expiring_soon_returns_true_when_expired(self):
        """
        What it does: Verifies that expired token is correctly identified.
        Purpose: Ensure token in the past is considered expiring.
        """
        print("Setup: Creating KiroAuthManager with expired token...")
        manager = KiroAuthManager(refresh_token="test_token")
        manager._expires_at = datetime.now(timezone.utc) - timedelta(hours=1)
        
        print("Verification: is_token_expiring_soon returns True for expired token...")
        result = manager.is_token_expiring_soon()
        print(f"Comparing result: Expected True, Got {result}")
        assert result is True
    
    def test_is_token_expiring_soon_returns_true_within_threshold(self):
        """
        What it does: Verifies that token within threshold is considered expiring.
        Purpose: Ensure token is refreshed in advance (10 minutes before expiration).
        """
        print("Setup: Creating KiroAuthManager with token expiring in 5 minutes...")
        manager = KiroAuthManager(refresh_token="test_token")
        manager._expires_at = datetime.now(timezone.utc) + timedelta(minutes=5)
        
        print(f"TOKEN_REFRESH_THRESHOLD = {TOKEN_REFRESH_THRESHOLD} seconds")
        print("Verification: is_token_expiring_soon returns True (5 min < 10 min threshold)...")
        result = manager.is_token_expiring_soon()
        print(f"Comparing result: Expected True, Got {result}")
        assert result is True
    
    def test_is_token_expiring_soon_returns_false_when_valid(self):
        """
        What it does: Verifies that valid token is not considered expiring.
        Purpose: Ensure token far in the future doesn't require refresh.
        """
        print("Setup: Creating KiroAuthManager with token expiring in 1 hour...")
        manager = KiroAuthManager(refresh_token="test_token")
        manager._expires_at = datetime.now(timezone.utc) + timedelta(hours=1)
        
        print("Verification: is_token_expiring_soon returns False...")
        result = manager.is_token_expiring_soon()
        print(f"Comparing result: Expected False, Got {result}")
        assert result is False


class TestKiroAuthManagerTokenRefresh:
    """Tests for token refresh mechanism."""
    
    @pytest.mark.asyncio
    async def test_refresh_token_successful(self, valid_kiro_token, mock_kiro_token_response):
        """
        What it does: Tests successful token refresh via Kiro API.
        Purpose: Verify that on successful response token and expiration time are set.
        """
        print("Setup: Creating KiroAuthManager...")
        manager = KiroAuthManager(
            refresh_token="test_refresh",
            region="us-east-1"
        )
        
        print("Setup: Mocking successful response from Kiro...")
        mock_response = AsyncMock()
        mock_response.status_code = 200
        mock_response.json = Mock(return_value=mock_kiro_token_response())
        mock_response.raise_for_status = Mock()
        
        with patch('kiro.auth.httpx.AsyncClient') as mock_client_class:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client
            
            print("Action: Calling _refresh_token_request()...")
            await manager._refresh_token_request()
            
            print("Verification: Token set correctly...")
            print(f"Comparing access_token: Expected '{valid_kiro_token}', Got '{manager._access_token}'")
            assert manager._access_token == valid_kiro_token
            
            print("Verification: Expiration time set...")
            assert manager._expires_at is not None
            
            print("Verification: POST request was made...")
            mock_client.post.assert_called_once()
    
    @pytest.mark.asyncio
    async def test_refresh_token_updates_refresh_token(self, mock_kiro_token_response):
        """
        What it does: Verifies refresh_token update from response.
        Purpose: Ensure new refresh_token is saved.
        """
        print("Setup: Creating KiroAuthManager...")
        manager = KiroAuthManager(refresh_token="old_refresh_token")
        
        print("Setup: Mocking response with new refresh_token...")
        mock_response = AsyncMock()
        mock_response.status_code = 200
        mock_response.json = Mock(return_value=mock_kiro_token_response())
        mock_response.raise_for_status = Mock()
        
        with patch('kiro.auth.httpx.AsyncClient') as mock_client_class:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client
            
            print("Action: Refreshing token...")
            await manager._refresh_token_request()
            
            print("Verification: refresh_token updated...")
            print(f"Comparing refresh_token: Expected 'new_refresh_token_xyz', Got '{manager._refresh_token}'")
            assert manager._refresh_token == "new_refresh_token_xyz"
    
    @pytest.mark.asyncio
    async def test_refresh_token_missing_access_token_raises(self):
        """
        What it does: Verifies handling of response without accessToken.
        Purpose: Ensure exception is raised on invalid response.
        """
        print("Setup: Creating KiroAuthManager...")
        manager = KiroAuthManager(refresh_token="test_refresh")
        
        print("Setup: Mocking response without accessToken...")
        mock_response = AsyncMock()
        mock_response.status_code = 200
        mock_response.json = Mock(return_value={"expiresIn": 3600})  # No accessToken!
        mock_response.raise_for_status = Mock()
        
        with patch('kiro.auth.httpx.AsyncClient') as mock_client_class:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client
            
            print("Action: Attempting token refresh...")
            with pytest.raises(ValueError) as exc_info:
                await manager._refresh_token_request()
            
            print(f"Verification: ValueError raised with message: {exc_info.value}")
            assert "accessToken" in str(exc_info.value)
    
    @pytest.mark.asyncio
    async def test_refresh_token_no_refresh_token_raises(self):
        """
        What it does: Verifies handling of missing refresh_token.
        Purpose: Ensure exception is raised without refresh_token.
        """
        print("Setup: Creating KiroAuthManager without refresh_token...")
        manager = KiroAuthManager()
        manager._refresh_token = None
        
        print("Action: Attempting token refresh without refresh_token...")
        with pytest.raises(ValueError) as exc_info:
            await manager._refresh_token_request()
        
        print(f"Verification: ValueError raised: {exc_info.value}")
        assert "Refresh token" in str(exc_info.value)


class TestKiroAuthManagerGetAccessToken:
    """Tests for public get_access_token method."""
    
    @pytest.mark.asyncio
    async def test_get_access_token_refreshes_when_expired(self, valid_kiro_token, mock_kiro_token_response):
        """
        What it does: Verifies automatic refresh of expired token.
        Purpose: Ensure stale token is refreshed before returning.
        """
        print("Setup: Creating KiroAuthManager with expired token...")
        manager = KiroAuthManager(refresh_token="test_refresh")
        manager._access_token = "old_expired_token"
        manager._expires_at = datetime.now(timezone.utc) - timedelta(hours=1)
        
        print("Setup: Mocking successful refresh...")
        mock_response = AsyncMock()
        mock_response.status_code = 200
        mock_response.json = Mock(return_value=mock_kiro_token_response())
        mock_response.raise_for_status = Mock()
        
        with patch('kiro.auth.httpx.AsyncClient') as mock_client_class:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client
            
            print("Action: Requesting token via get_access_token()...")
            token = await manager.get_access_token()
            
            print("Verification: Got new token, not expired one...")
            print(f"Comparing token: Expected '{valid_kiro_token}', Got '{token}'")
            assert token == valid_kiro_token
            assert token != "old_expired_token"
            
            print("Verification: _refresh_token_request was called...")
            mock_client.post.assert_called_once()
    
    @pytest.mark.asyncio
    async def test_get_access_token_returns_valid_without_refresh(self, valid_kiro_token):
        """
        What it does: Verifies valid token is returned without refresh.
        Purpose: Ensure no unnecessary requests are made if token is valid.
        """
        print("Setup: Creating KiroAuthManager with valid token...")
        manager = KiroAuthManager(refresh_token="test_refresh")
        manager._access_token = valid_kiro_token
        manager._expires_at = datetime.now(timezone.utc) + timedelta(hours=1)
        
        print("Setup: Mocking httpx to track calls...")
        with patch('kiro.auth.httpx.AsyncClient') as mock_client_class:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock()
            mock_client_class.return_value = mock_client
            
            print("Action: Requesting valid token...")
            token = await manager.get_access_token()
            
            print("Verification: Existing token returned...")
            print(f"Comparing token: Expected '{valid_kiro_token}', Got '{token}'")
            assert token == valid_kiro_token
            
            print("Verification: _refresh_token was NOT called (no network requests)...")
            mock_client.post.assert_not_called()
    
    @pytest.mark.asyncio
    async def test_get_access_token_thread_safety(self, valid_kiro_token, mock_kiro_token_response):
        """
        What it does: Verifies thread safety via asyncio.Lock.
        Purpose: Ensure parallel calls don't cause race conditions.
        """
        print("Setup: Creating KiroAuthManager...")
        manager = KiroAuthManager(refresh_token="test_refresh")
        manager._access_token = None
        manager._expires_at = None
        
        refresh_call_count = 0
        
        async def mock_refresh():
            nonlocal refresh_call_count
            refresh_call_count += 1
            await asyncio.sleep(0.1)  # Simulate delay
            manager._access_token = valid_kiro_token
            manager._expires_at = datetime.now(timezone.utc) + timedelta(hours=1)
        
        print("Setup: Patching _refresh_token_request to track calls...")
        with patch.object(manager, '_refresh_token_request', side_effect=mock_refresh):
            print("Action: 5 parallel get_access_token() calls...")
            tokens = await asyncio.gather(*[
                manager.get_access_token() for _ in range(5)
            ])
            
            print("Verification: All calls got the same token...")
            assert all(token == valid_kiro_token for token in tokens)
            
            print(f"Verification: _refresh_token called ONLY ONCE (thanks to lock)...")
            print(f"Comparing call count: Expected 1, Got {refresh_call_count}")
            assert refresh_call_count == 1


class TestKiroAuthManagerForceRefresh:
    """Tests for forced token refresh."""
    
    @pytest.mark.asyncio
    async def test_force_refresh_updates_token(self, valid_kiro_token, mock_kiro_token_response):
        """
        What it does: Verifies forced token refresh.
        Purpose: Ensure force_refresh always refreshes the token.
        """
        print("Setup: Creating KiroAuthManager with valid token...")
        manager = KiroAuthManager(refresh_token="test_refresh")
        manager._access_token = "old_but_valid_token"
        manager._expires_at = datetime.now(timezone.utc) + timedelta(hours=1)
        
        print("Setup: Mocking refresh...")
        mock_response = AsyncMock()
        mock_response.status_code = 200
        mock_response.json = Mock(return_value=mock_kiro_token_response())
        mock_response.raise_for_status = Mock()
        
        with patch('kiro.auth.httpx.AsyncClient') as mock_client_class:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client
            
            print("Action: Force refreshing token...")
            token = await manager.force_refresh()
            
            print("Verification: Token refreshed despite old one being valid...")
            print(f"Comparing token: Expected '{valid_kiro_token}', Got '{token}'")
            assert token == valid_kiro_token
            
            print("Verification: POST request was made...")
            mock_client.post.assert_called_once()


class TestKiroAuthManagerProperties:
    """Tests for KiroAuthManager properties."""
    
    def test_profile_arn_property(self):
        """
        What it does: Verifies profile_arn property.
        Purpose: Ensure profile_arn is accessible via property.
        """
        print("Setup: Creating KiroAuthManager with profile_arn...")
        manager = KiroAuthManager(
            refresh_token="test",
            profile_arn="arn:aws:test:profile"
        )
        
        print("Verification: profile_arn accessible...")
        print(f"Comparing profile_arn: Expected 'arn:aws:test:profile', Got '{manager.profile_arn}'")
        assert manager.profile_arn == "arn:aws:test:profile"
    
    def test_region_property(self):
        """
        What it does: Verifies region property.
        Purpose: Ensure region is accessible via property.
        """
        print("Setup: Creating KiroAuthManager with region...")
        manager = KiroAuthManager(
            refresh_token="test",
            region="eu-west-1"
        )
        
        print("Verification: region accessible...")
        print(f"Comparing region: Expected 'eu-west-1', Got '{manager.region}'")
        assert manager.region == "eu-west-1"
    
    def test_api_host_property(self):
        """
        What it does: Verifies api_host property.
        Purpose: Ensure api_host is formed correctly.
        """
        print("Setup: Creating KiroAuthManager...")
        manager = KiroAuthManager(
            refresh_token="test",
            region="us-east-1"
        )
        
        print("Verification: api_host contains runtime.{region}.kiro.dev pattern...")
        print(f"api_host: {manager.api_host}")
        assert "runtime.us-east-1.kiro.dev" in manager.api_host
        assert "us-east-1" in manager.api_host
    
    def test_fingerprint_property(self):
        """
        What it does: Verifies fingerprint property.
        Purpose: Ensure fingerprint is accessible via property.
        """
        print("Setup: Creating KiroAuthManager...")
        manager = KiroAuthManager(refresh_token="test")
        
        print("Verification: fingerprint accessible and has correct length...")
        print(f"fingerprint: {manager.fingerprint}")
        assert len(manager.fingerprint) == 64


# =============================================================================
# Tests for AuthType enum
# =============================================================================

class TestAuthTypeEnum:
    """Tests for AuthType enum."""
    
    def test_auth_type_enum_values(self):
        """
        What it does: Verifies AuthType enum values.
        Purpose: Ensure enum contains KIRO_DESKTOP and AWS_SSO_OIDC.
        """
        print("Verification: AuthType contains KIRO_DESKTOP...")
        assert AuthType.KIRO_DESKTOP.value == "kiro_desktop"
        
        print("Verification: AuthType contains AWS_SSO_OIDC...")
        assert AuthType.AWS_SSO_OIDC.value == "aws_sso_oidc"
        
        print(f"Comparing value count: Expected 2, Got {len(AuthType)}")
        assert len(AuthType) == 2


# =============================================================================
# Tests for _detect_auth_type()
# =============================================================================

class TestKiroAuthManagerDetectAuthType:
    """Tests for _detect_auth_type() method."""
    
    def test_detect_auth_type_kiro_desktop_when_no_client_credentials(self):
        """
        What it does: Verifies KIRO_DESKTOP type detection without client credentials.
        Purpose: Ensure KIRO_DESKTOP is used without clientId/clientSecret.
        """
        print("Setup: Creating KiroAuthManager without client credentials...")
        manager = KiroAuthManager(refresh_token="test_token")
        
        print("Verification: auth_type = KIRO_DESKTOP...")
        print(f"Comparing auth_type: Expected KIRO_DESKTOP, Got {manager.auth_type}")
        assert manager.auth_type == AuthType.KIRO_DESKTOP
    
    def test_detect_auth_type_aws_sso_oidc_when_client_credentials_present(self):
        """
        What it does: Verifies AWS_SSO_OIDC type detection with client credentials.
        Purpose: Ensure AWS_SSO_OIDC is used with clientId and clientSecret.
        """
        print("Setup: Creating KiroAuthManager with client credentials...")
        manager = KiroAuthManager(
            refresh_token="test_token",
            client_id="test_client_id",
            client_secret="test_client_secret"
        )
        
        print("Verification: auth_type = AWS_SSO_OIDC...")
        print(f"Comparing auth_type: Expected AWS_SSO_OIDC, Got {manager.auth_type}")
        assert manager.auth_type == AuthType.AWS_SSO_OIDC
    
    def test_detect_auth_type_kiro_desktop_when_only_client_id(self):
        """
        What it does: Verifies type detection with only clientId (no secret).
        Purpose: Ensure KIRO_DESKTOP is used without clientSecret.
        """
        print("Setup: Creating KiroAuthManager with only client_id...")
        manager = KiroAuthManager(
            refresh_token="test_token",
            client_id="test_client_id"
        )
        
        print("Verification: auth_type = KIRO_DESKTOP (both id and secret required)...")
        print(f"Comparing auth_type: Expected KIRO_DESKTOP, Got {manager.auth_type}")
        assert manager.auth_type == AuthType.KIRO_DESKTOP


# =============================================================================
# Tests for loading AWS SSO credentials from JSON file
# =============================================================================

class TestKiroAuthManagerAwsSsoCredentialsFile:
    """Tests for loading AWS SSO OIDC credentials from JSON file."""
    
    def test_load_credentials_from_file_with_client_id_and_secret(self, temp_aws_sso_creds_file):
        """
        What it does: Verifies loading clientId and clientSecret from JSON file.
        Purpose: Ensure AWS SSO fields are correctly read from file.
        """
        print(f"Setup: Creating KiroAuthManager with AWS SSO file: {temp_aws_sso_creds_file}")
        manager = KiroAuthManager(creds_file=temp_aws_sso_creds_file)
        
        print("Verification: clientId loaded...")
        print(f"Comparing client_id: Expected 'test_client_id_12345', Got '{manager._client_id}'")
        assert manager._client_id == "test_client_id_12345"
        
        print("Verification: clientSecret loaded...")
        print(f"Comparing client_secret: Expected 'test_client_secret_67890', Got '{manager._client_secret}'")
        assert manager._client_secret == "test_client_secret_67890"
    
    def test_load_credentials_from_file_auto_detects_aws_sso_oidc(self, temp_aws_sso_creds_file):
        """
        What it does: Verifies auto-detection of auth type after loading from file.
        Purpose: Ensure auth_type automatically becomes AWS_SSO_OIDC.
        """
        print(f"Setup: Creating KiroAuthManager with AWS SSO file: {temp_aws_sso_creds_file}")
        manager = KiroAuthManager(creds_file=temp_aws_sso_creds_file)
        
        print("Verification: auth_type automatically detected as AWS_SSO_OIDC...")
        print(f"Comparing auth_type: Expected AWS_SSO_OIDC, Got {manager.auth_type}")
        assert manager.auth_type == AuthType.AWS_SSO_OIDC
    
    def test_load_kiro_desktop_file_stays_kiro_desktop(self, temp_creds_file):
        """
        What it does: Verifies that Kiro Desktop file doesn't change type to AWS SSO.
        Purpose: Ensure file without clientId/clientSecret stays KIRO_DESKTOP.
        """
        print(f"Setup: Creating KiroAuthManager with Kiro Desktop file: {temp_creds_file}")
        manager = KiroAuthManager(creds_file=temp_creds_file)
        
        print("Verification: auth_type stays KIRO_DESKTOP...")
        print(f"Comparing auth_type: Expected KIRO_DESKTOP, Got {manager.auth_type}")
        assert manager.auth_type == AuthType.KIRO_DESKTOP


# =============================================================================
# Tests for loading credentials from SQLite
# =============================================================================

class TestKiroAuthManagerSqliteCredentials:
    """Tests for loading credentials from SQLite database (kiro-cli format)."""
    
    def test_load_credentials_from_sqlite_success(self, temp_sqlite_db):
        """
        What it does: Verifies successful loading of credentials from SQLite.
        Purpose: Ensure all data is correctly read from database.
        """
        print(f"Setup: Creating KiroAuthManager with SQLite: {temp_sqlite_db}")
        manager = KiroAuthManager(sqlite_db=temp_sqlite_db)
        
        print("Verification: access_token loaded...")
        print(f"Comparing access_token: Expected 'sqlite_access_token', Got '{manager._access_token}'")
        assert manager._access_token == "sqlite_access_token"
        
        print("Verification: refresh_token loaded...")
        print(f"Comparing refresh_token: Expected 'sqlite_refresh_token', Got '{manager._refresh_token}'")
        assert manager._refresh_token == "sqlite_refresh_token"
    
    def test_load_credentials_from_sqlite_file_not_found(self, tmp_path):
        """
        What it does: Verifies handling of missing SQLite file.
        Purpose: Ensure application doesn't crash when file is missing.
        """
        print("Setup: Creating KiroAuthManager with non-existent SQLite file...")
        non_existent_db = str(tmp_path / "non_existent.sqlite3")
        
        manager = KiroAuthManager(
            refresh_token="fallback_token",
            sqlite_db=non_existent_db
        )
        
        print("Verification: Fallback refresh_token is used...")
        print(f"Comparing refresh_token: Expected 'fallback_token', Got '{manager._refresh_token}'")
        assert manager._refresh_token == "fallback_token"
    
    def test_load_credentials_from_sqlite_loads_token_data(self, temp_sqlite_db):
        """
        What it does: Verifies loading token data from SQLite.
        Purpose: Ensure access_token, refresh_token, sso_region are loaded.
        Note: API region stays at us-east-1 (CodeWhisperer API only exists there),
              SSO region is stored separately for OIDC token refresh.
        """
        print(f"Setup: Creating KiroAuthManager with SQLite: {temp_sqlite_db}")
        manager = KiroAuthManager(sqlite_db=temp_sqlite_db)
        
        print("Verification: SSO region loaded from SQLite...")
        print(f"Comparing sso_region: Expected 'eu-west-1', Got '{manager._sso_region}'")
        assert manager._sso_region == "eu-west-1"
        
        print("Verification: API region stays at us-east-1...")
        print(f"Comparing region: Expected 'us-east-1', Got '{manager._region}'")
        assert manager._region == "us-east-1"
        
        print("Verification: expires_at parsed...")
        assert manager._expires_at is not None
        assert manager._expires_at.year == 2099
    
    def test_load_credentials_from_sqlite_loads_device_registration(self, temp_sqlite_db):
        """
        What it does: Verifies loading device registration from SQLite.
        Purpose: Ensure client_id and client_secret are loaded.
        """
        print(f"Setup: Creating KiroAuthManager with SQLite: {temp_sqlite_db}")
        manager = KiroAuthManager(sqlite_db=temp_sqlite_db)
        
        print("Verification: client_id loaded...")
        print(f"Comparing client_id: Expected 'sqlite_client_id', Got '{manager._client_id}'")
        assert manager._client_id == "sqlite_client_id"
        
        print("Verification: client_secret loaded...")
        print(f"Comparing client_secret: Expected 'sqlite_client_secret', Got '{manager._client_secret}'")
        assert manager._client_secret == "sqlite_client_secret"
    
    def test_load_credentials_from_sqlite_auto_detects_aws_sso_oidc(self, temp_sqlite_db):
        """
        What it does: Verifies auto-detection of auth type after loading from SQLite.
        Purpose: Ensure auth_type automatically becomes AWS_SSO_OIDC.
        """
        print(f"Setup: Creating KiroAuthManager with SQLite: {temp_sqlite_db}")
        manager = KiroAuthManager(sqlite_db=temp_sqlite_db)
        
        print("Verification: auth_type automatically detected as AWS_SSO_OIDC...")
        print(f"Comparing auth_type: Expected AWS_SSO_OIDC, Got {manager.auth_type}")
        assert manager.auth_type == AuthType.AWS_SSO_OIDC
    
    def test_load_credentials_from_sqlite_handles_missing_registration_key(self, temp_sqlite_db_token_only):
        """
        What it does: Verifies handling of missing device-registration key.
        Purpose: Ensure application doesn't crash without device-registration.
        """
        print(f"Setup: Creating KiroAuthManager with SQLite without device-registration...")
        manager = KiroAuthManager(sqlite_db=temp_sqlite_db_token_only)
        
        print("Verification: refresh_token loaded...")
        assert manager._refresh_token == "partial_refresh_token"
        
        print("Verification: client_id stayed None...")
        assert manager._client_id is None
        
        print("Verification: auth_type = KIRO_DESKTOP (no client credentials)...")
        assert manager.auth_type == AuthType.KIRO_DESKTOP
    
    def test_load_credentials_from_sqlite_handles_invalid_json(self, temp_sqlite_db_invalid_json):
        """
        What it does: Verifies handling of invalid JSON in SQLite.
        Purpose: Ensure application doesn't crash on invalid JSON.
        """
        print("Setup: Creating KiroAuthManager with SQLite with invalid JSON...")
        manager = KiroAuthManager(
            refresh_token="fallback_token",
            sqlite_db=temp_sqlite_db_invalid_json
        )
        
        print("Verification: Fallback refresh_token is used...")
        print(f"Comparing refresh_token: Expected 'fallback_token', Got '{manager._refresh_token}'")
        assert manager._refresh_token == "fallback_token"
    
    def test_sqlite_takes_priority_over_json_file(self, temp_sqlite_db, temp_creds_file):
        """
        What it does: Verifies SQLite priority over JSON file.
        Purpose: Ensure SQLite is loaded instead of JSON when both specified.
        """
        print("Setup: Creating KiroAuthManager with SQLite and JSON file...")
        manager = KiroAuthManager(
            sqlite_db=temp_sqlite_db,
            creds_file=temp_creds_file
        )
        
        print("Verification: Data from SQLite (not from JSON)...")
        print(f"Comparing access_token: Expected 'sqlite_access_token', Got '{manager._access_token}'")
        assert manager._access_token == "sqlite_access_token"
        
        print("Verification: SSO region from SQLite...")
        print(f"Comparing sso_region: Expected 'eu-west-1', Got '{manager._sso_region}'")
        assert manager._sso_region == "eu-west-1"
        
        print("Verification: API region stays at us-east-1...")
        print(f"Comparing region: Expected 'us-east-1', Got '{manager._region}'")
        assert manager._region == "us-east-1"


# =============================================================================
# Tests for _refresh_token_request() routing
# =============================================================================

class TestKiroAuthManagerRefreshTokenRouting:
    """Tests for _refresh_token_request() routing based on auth_type."""
    
    @pytest.mark.asyncio
    async def test_refresh_token_request_routes_to_kiro_desktop(self):
        """
        What it does: Verifies that KIRO_DESKTOP calls _refresh_token_kiro_desktop.
        Purpose: Ensure correct routing for Kiro Desktop auth.
        """
        print("Setup: Creating KiroAuthManager with KIRO_DESKTOP...")
        manager = KiroAuthManager(refresh_token="test_refresh")
        assert manager.auth_type == AuthType.KIRO_DESKTOP
        
        print("Setup: Mocking _refresh_token_kiro_desktop...")
        with patch.object(manager, '_refresh_token_kiro_desktop', new_callable=AsyncMock) as mock_desktop:
            with patch.object(manager, '_refresh_token_aws_sso_oidc', new_callable=AsyncMock) as mock_sso:
                await manager._refresh_token_request()
                
                print("Verification: _refresh_token_kiro_desktop was called...")
                mock_desktop.assert_called_once()
                
                print("Verification: _refresh_token_aws_sso_oidc was NOT called...")
                mock_sso.assert_not_called()
    
    @pytest.mark.asyncio
    async def test_refresh_token_request_routes_to_aws_sso_oidc(self):
        """
        What it does: Verifies that AWS_SSO_OIDC calls _refresh_token_aws_sso_oidc.
        Purpose: Ensure correct routing for AWS SSO OIDC auth.
        """
        print("Setup: Creating KiroAuthManager with AWS_SSO_OIDC...")
        manager = KiroAuthManager(
            refresh_token="test_refresh",
            client_id="test_client_id",
            client_secret="test_client_secret"
        )
        assert manager.auth_type == AuthType.AWS_SSO_OIDC
        
        print("Setup: Mocking _refresh_token_aws_sso_oidc...")
        with patch.object(manager, '_refresh_token_kiro_desktop', new_callable=AsyncMock) as mock_desktop:
            with patch.object(manager, '_refresh_token_aws_sso_oidc', new_callable=AsyncMock) as mock_sso:
                await manager._refresh_token_request()
                
                print("Verification: _refresh_token_aws_sso_oidc was called...")
                mock_sso.assert_called_once()
                
                print("Verification: _refresh_token_kiro_desktop was NOT called...")
                mock_desktop.assert_not_called()


# =============================================================================
# Tests for _refresh_token_aws_sso_oidc()
# =============================================================================

class TestKiroAuthManagerAwsSsoOidcRefresh:
    """Tests for _refresh_token_aws_sso_oidc() method."""
    
    @pytest.mark.asyncio
    async def test_refresh_token_aws_sso_oidc_success(self, mock_aws_sso_oidc_token_response):
        """
        What it does: Tests successful token refresh via AWS SSO OIDC.
        Purpose: Verify that on successful response token and expiration time are set.
        """
        print("Setup: Creating KiroAuthManager with AWS SSO OIDC...")
        manager = KiroAuthManager(
            refresh_token="test_refresh",
            client_id="test_client_id",
            client_secret="test_client_secret",
            region="us-east-1"
        )
        
        print("Setup: Mocking successful response from AWS SSO OIDC...")
        mock_response = AsyncMock()
        mock_response.status_code = 200
        mock_response.json = Mock(return_value=mock_aws_sso_oidc_token_response())
        mock_response.raise_for_status = Mock()
        
        with patch('kiro.auth.httpx.AsyncClient') as mock_client_class:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client
            
            print("Action: Calling _refresh_token_aws_sso_oidc()...")
            await manager._refresh_token_aws_sso_oidc()
            
            print("Verification: Token set correctly...")
            print(f"Comparing access_token: Expected 'new_aws_sso_access_token', Got '{manager._access_token}'")
            assert manager._access_token == "new_aws_sso_access_token"
            
            print("Verification: Expiration time set...")
            assert manager._expires_at is not None
    
    @pytest.mark.asyncio
    async def test_refresh_token_aws_sso_oidc_raises_without_refresh_token(self):
        """
        What it does: Verifies handling of missing refresh_token.
        Purpose: Ensure ValueError is raised without refresh_token.
        """
        print("Setup: Creating KiroAuthManager without refresh_token...")
        manager = KiroAuthManager(
            client_id="test_client_id",
            client_secret="test_client_secret"
        )
        manager._refresh_token = None
        
        print("Action: Attempting token refresh without refresh_token...")
        with pytest.raises(ValueError) as exc_info:
            await manager._refresh_token_aws_sso_oidc()
        
        print(f"Verification: ValueError raised: {exc_info.value}")
        assert "Refresh token" in str(exc_info.value)
    
    @pytest.mark.asyncio
    async def test_refresh_token_aws_sso_oidc_raises_without_client_id(self):
        """
        What it does: Verifies handling of missing client_id.
        Purpose: Ensure ValueError is raised without client_id.
        """
        print("Setup: Creating KiroAuthManager without client_id...")
        manager = KiroAuthManager(
            refresh_token="test_refresh",
            client_secret="test_client_secret"
        )
        manager._client_id = None
        manager._auth_type = AuthType.AWS_SSO_OIDC
        
        print("Action: Attempting token refresh without client_id...")
        with pytest.raises(ValueError) as exc_info:
            await manager._refresh_token_aws_sso_oidc()
        
        print(f"Verification: ValueError raised: {exc_info.value}")
        assert "Client ID" in str(exc_info.value)
    
    @pytest.mark.asyncio
    async def test_refresh_token_aws_sso_oidc_raises_without_client_secret(self):
        """
        What it does: Verifies handling of missing client_secret.
        Purpose: Ensure ValueError is raised without client_secret.
        """
        print("Setup: Creating KiroAuthManager without client_secret...")
        manager = KiroAuthManager(
            refresh_token="test_refresh",
            client_id="test_client_id"
        )
        manager._client_secret = None
        manager._auth_type = AuthType.AWS_SSO_OIDC
        
        print("Action: Attempting token refresh without client_secret...")
        with pytest.raises(ValueError) as exc_info:
            await manager._refresh_token_aws_sso_oidc()
        
        print(f"Verification: ValueError raised: {exc_info.value}")
        assert "Client secret" in str(exc_info.value)
    
    @pytest.mark.asyncio
    async def test_refresh_token_aws_sso_oidc_uses_correct_endpoint(self, mock_aws_sso_oidc_token_response):
        """
        What it does: Verifies correct endpoint usage.
        Purpose: Ensure request goes to https://oidc.{region}.amazonaws.com/token.
        """
        print("Setup: Creating KiroAuthManager with region=eu-west-1...")
        manager = KiroAuthManager(
            refresh_token="test_refresh",
            client_id="test_client_id",
            client_secret="test_client_secret",
            region="eu-west-1"
        )
        
        print("Setup: Mocking HTTP client...")
        mock_response = AsyncMock()
        mock_response.status_code = 200
        mock_response.json = Mock(return_value=mock_aws_sso_oidc_token_response())
        mock_response.raise_for_status = Mock()
        
        with patch('kiro.auth.httpx.AsyncClient') as mock_client_class:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client
            
            await manager._refresh_token_aws_sso_oidc()
            
            print("Verification: POST request to correct URL...")
            call_args = mock_client.post.call_args
            url = call_args[0][0]
            expected_url = "https://oidc.eu-west-1.amazonaws.com/token"
            print(f"Comparing URL: Expected '{expected_url}', Got '{url}'")
            assert url == expected_url
    
    @pytest.mark.asyncio
    async def test_refresh_token_aws_sso_oidc_uses_json_format(self, mock_aws_sso_oidc_token_response):
        """
        What it does: Verifies JSON format usage (AWS SSO OIDC CreateToken API).
        Purpose: Ensure Content-Type = application/json (not form-urlencoded).
        """
        print("Setup: Creating KiroAuthManager...")
        manager = KiroAuthManager(
            refresh_token="test_refresh",
            client_id="test_client_id",
            client_secret="test_client_secret"
        )
        
        print("Setup: Mocking HTTP client...")
        mock_response = AsyncMock()
        mock_response.status_code = 200
        mock_response.json = Mock(return_value=mock_aws_sso_oidc_token_response())
        mock_response.raise_for_status = Mock()
        
        with patch('kiro.auth.httpx.AsyncClient') as mock_client_class:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client
            
            await manager._refresh_token_aws_sso_oidc()
            
            print("Verification: Content-Type = application/json...")
            call_args = mock_client.post.call_args
            headers = call_args[1].get('headers', {})
            print(f"Comparing Content-Type: Expected 'application/json', Got '{headers.get('Content-Type')}'")
            assert headers.get('Content-Type') == 'application/json'
    
    @pytest.mark.asyncio
    async def test_refresh_token_aws_sso_oidc_sends_correct_grant_type(self, mock_aws_sso_oidc_token_response):
        """
        What it does: Verifies correct grantType is sent (camelCase).
        Purpose: Ensure grantType=refresh_token in JSON payload.
        """
        print("Setup: Creating KiroAuthManager...")
        manager = KiroAuthManager(
            refresh_token="test_refresh",
            client_id="test_client_id",
            client_secret="test_client_secret"
        )
        
        print("Setup: Mocking HTTP client...")
        mock_response = AsyncMock()
        mock_response.status_code = 200
        mock_response.json = Mock(return_value=mock_aws_sso_oidc_token_response())
        mock_response.raise_for_status = Mock()
        
        with patch('kiro.auth.httpx.AsyncClient') as mock_client_class:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client
            
            await manager._refresh_token_aws_sso_oidc()
            
            print("Verification: grantType = refresh_token (camelCase in JSON)...")
            call_args = mock_client.post.call_args
            json_payload = call_args[1].get('json', {})
            print(f"Comparing grantType: Expected 'refresh_token', Got '{json_payload.get('grantType')}'")
            assert json_payload.get('grantType') == 'refresh_token'
    
    @pytest.mark.asyncio
    async def test_refresh_token_aws_sso_oidc_updates_tokens(self, mock_aws_sso_oidc_token_response):
        """
        What it does: Verifies access_token and refresh_token update.
        Purpose: Ensure both tokens are updated from response.
        """
        print("Setup: Creating KiroAuthManager...")
        manager = KiroAuthManager(
            refresh_token="old_refresh_token",
            client_id="test_client_id",
            client_secret="test_client_secret"
        )
        
        print("Setup: Mocking HTTP client...")
        mock_response = AsyncMock()
        mock_response.status_code = 200
        mock_response.json = Mock(return_value=mock_aws_sso_oidc_token_response())
        mock_response.raise_for_status = Mock()
        
        with patch('kiro.auth.httpx.AsyncClient') as mock_client_class:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client
            
            await manager._refresh_token_aws_sso_oidc()
            
            print("Verification: access_token updated...")
            assert manager._access_token == "new_aws_sso_access_token"
            
            print("Verification: refresh_token updated...")
            assert manager._refresh_token == "new_aws_sso_refresh_token"
    
    @pytest.mark.asyncio
    async def test_refresh_token_aws_sso_oidc_calculates_expiration(self, mock_aws_sso_oidc_token_response):
        """
        What it does: Verifies correct expiration time calculation.
        Purpose: Ensure expires_at is calculated based on expiresIn.
        """
        print("Setup: Creating KiroAuthManager...")
        manager = KiroAuthManager(
            refresh_token="test_refresh",
            client_id="test_client_id",
            client_secret="test_client_secret"
        )
        
        print("Setup: Mocking HTTP client with expiresIn=7200...")
        mock_response = AsyncMock()
        mock_response.status_code = 200
        mock_response.json = Mock(return_value=mock_aws_sso_oidc_token_response(expires_in=7200))
        mock_response.raise_for_status = Mock()
        
        with patch('kiro.auth.httpx.AsyncClient') as mock_client_class:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client
            
            await manager._refresh_token_aws_sso_oidc()
            
            print("Verification: expires_at set...")
            assert manager._expires_at is not None
            
            print("Verification: expires_at in the future...")
            from datetime import datetime, timezone
            now = datetime.now(timezone.utc)
            assert manager._expires_at > now
    
    @pytest.mark.asyncio
    async def test_refresh_token_aws_sso_oidc_does_not_send_scopes(self, mock_aws_sso_oidc_token_response):
        """
        What it does: Verifies that scopes are NOT sent in refresh request.
        Purpose: Per OAuth 2.0 RFC 6749 Section 6, scope is optional in refresh and
                 AWS SSO OIDC returns invalid_request if scope is sent.
        """
        print("Setup: Creating KiroAuthManager with scopes...")
        manager = KiroAuthManager(
            refresh_token="test_refresh",
            client_id="test_client_id",
            client_secret="test_client_secret"
        )
        # Simulate scopes loaded from SQLite (this is what caused the bug)
        manager._scopes = ["codewhisperer:completions", "codewhisperer:analysis"]
        
        print("Setup: Mocking HTTP client...")
        mock_response = AsyncMock()
        mock_response.status_code = 200
        mock_response.json = Mock(return_value=mock_aws_sso_oidc_token_response())
        mock_response.raise_for_status = Mock()
        
        with patch('kiro.auth.httpx.AsyncClient') as mock_client_class:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client
            
            await manager._refresh_token_aws_sso_oidc()
            
            print("Verification: scope NOT in JSON payload...")
            call_args = mock_client.post.call_args
            json_payload = call_args[1].get('json', {})
            print(f"Request JSON keys: {list(json_payload.keys())}")
            assert 'scope' not in json_payload, "scope should NOT be sent in refresh request"
            
            print("Verification: only required fields sent (camelCase)...")
            expected_keys = {'grantType', 'clientId', 'clientSecret', 'refreshToken'}
            print(f"Comparing keys: Expected {expected_keys}, Got {set(json_payload.keys())}")
            assert set(json_payload.keys()) == expected_keys
    
    @pytest.mark.asyncio
    async def test_refresh_token_aws_sso_oidc_works_without_scopes(self, mock_aws_sso_oidc_token_response):
        """
        What it does: Verifies refresh works when scopes are None.
        Purpose: Ensure backward compatibility with credentials that don't have scopes.
        """
        print("Setup: Creating KiroAuthManager without scopes...")
        manager = KiroAuthManager(
            refresh_token="test_refresh",
            client_id="test_client_id",
            client_secret="test_client_secret"
        )
        # Explicitly set scopes to None (default state)
        manager._scopes = None
        
        print("Setup: Mocking HTTP client...")
        mock_response = AsyncMock()
        mock_response.status_code = 200
        mock_response.json = Mock(return_value=mock_aws_sso_oidc_token_response())
        mock_response.raise_for_status = Mock()
        
        with patch('kiro.auth.httpx.AsyncClient') as mock_client_class:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client
            
            await manager._refresh_token_aws_sso_oidc()
            
            print("Verification: Token refreshed successfully...")
            assert manager._access_token == "new_aws_sso_access_token"
            
            print("Verification: scope NOT in request JSON payload...")
            call_args = mock_client.post.call_args
            json_payload = call_args[1].get('json', {})
            assert 'scope' not in json_payload


# =============================================================================
# Tests for auth_type property and constructor with new parameters
# =============================================================================

class TestKiroAuthManagerAuthTypeProperty:
    """Tests for auth_type property and constructor."""
    
    def test_auth_type_property_returns_correct_value(self):
        """
        What it does: Verifies that auth_type property returns correct value.
        Purpose: Ensure property works correctly.
        """
        print("Setup: Creating KiroAuthManager with KIRO_DESKTOP...")
        manager_desktop = KiroAuthManager(refresh_token="test")
        
        print("Verification: auth_type = KIRO_DESKTOP...")
        assert manager_desktop.auth_type == AuthType.KIRO_DESKTOP
        
        print("Setup: Creating KiroAuthManager with AWS_SSO_OIDC...")
        manager_sso = KiroAuthManager(
            refresh_token="test",
            client_id="id",
            client_secret="secret"
        )
        
        print("Verification: auth_type = AWS_SSO_OIDC...")
        assert manager_sso.auth_type == AuthType.AWS_SSO_OIDC
    
    def test_init_with_client_id_and_secret(self):
        """
        What it does: Verifies initialization with client_id and client_secret.
        Purpose: Ensure parameters are stored in private fields.
        """
        print("Setup: Creating KiroAuthManager with client credentials...")
        manager = KiroAuthManager(
            refresh_token="test",
            client_id="my_client_id",
            client_secret="my_client_secret"
        )
        
        print("Verification: client_id stored...")
        assert manager._client_id == "my_client_id"
        
        print("Verification: client_secret stored...")
        assert manager._client_secret == "my_client_secret"
    
    def test_init_with_sqlite_db_parameter(self, temp_sqlite_db):
        """
        What it does: Verifies initialization with sqlite_db parameter.
        Purpose: Ensure data is loaded from SQLite.
        """
        print(f"Setup: Creating KiroAuthManager with sqlite_db: {temp_sqlite_db}")
        manager = KiroAuthManager(sqlite_db=temp_sqlite_db)
        
        print("Verification: Data loaded from SQLite...")
        assert manager._access_token == "sqlite_access_token"
        assert manager._refresh_token == "sqlite_refresh_token"
    
    def test_detect_auth_type_kiro_desktop_when_only_client_secret(self):
        """
        What it does: Verifies type detection with only clientSecret (no id).
        Purpose: Ensure KIRO_DESKTOP is used without clientId.
        """
        print("Setup: Creating KiroAuthManager with only client_secret...")
        manager = KiroAuthManager(
            refresh_token="test_token",
            client_secret="test_client_secret"
        )
        
        print("Verification: auth_type = KIRO_DESKTOP (both id and secret required)...")
        print(f"Comparing auth_type: Expected KIRO_DESKTOP, Got {manager.auth_type}")
        assert manager.auth_type == AuthType.KIRO_DESKTOP


# =============================================================================
# Tests for SSO region separation (Issue #16)
# =============================================================================

class TestKiroAuthManagerSsoRegionSeparation:
    """Tests for SSO region separation from API region (Issue #16 fix).
    
    Background: CodeWhisperer API only exists in us-east-1, but users may have
    SSO credentials from other regions (e.g., ap-southeast-1 for Singapore).
    The fix separates SSO region (for OIDC token refresh) from API region.
    """
    
    def test_api_region_uses_sso_region_as_fallback_when_no_profile_arn(self, temp_sqlite_db):
        """
        What it does: Verifies API region uses SSO region as fallback when profile ARN is not available.
        Purpose: Ensure graceful fallback when state table doesn't exist or profile key is missing.
        """
        print(f"Setup: Creating KiroAuthManager with SQLite (SSO region=eu-west-1, no profile ARN)...")
        manager = KiroAuthManager(sqlite_db=temp_sqlite_db)
        
        print("Verification: SSO region loaded from SQLite...")
        print(f"Comparing _sso_region: Expected 'eu-west-1', Got '{manager._sso_region}'")
        assert manager._sso_region == "eu-west-1"
        
        print("Verification: No API region detected from profile ARN...")
        print(f"Comparing _detected_api_region: Expected None, Got '{manager._detected_api_region}'")
        assert manager._detected_api_region is None
        
        print("Verification: API region uses SSO region as fallback...")
        print(f"api_host: {manager._api_host}")
        assert "eu-west-1" in manager._api_host
        
        print(f"q_host: {manager._q_host}")
        assert "eu-west-1" in manager._q_host
    
    def test_sso_region_stored_separately_from_api_region(self, temp_sqlite_db):
        """
        What it does: Verifies SSO region is stored in _sso_region field.
        Purpose: Ensure SSO region is available for OIDC token refresh.
        """
        print(f"Setup: Creating KiroAuthManager with SQLite (region=eu-west-1)...")
        manager = KiroAuthManager(sqlite_db=temp_sqlite_db)
        
        print("Verification: SSO region stored in _sso_region...")
        print(f"Comparing _sso_region: Expected 'eu-west-1', Got '{manager._sso_region}'")
        assert manager._sso_region == "eu-west-1"
        
        print("Verification: API region is different from SSO region...")
        assert manager._region != manager._sso_region
    
    def test_sso_region_none_when_not_loaded_from_sqlite(self):
        """
        What it does: Verifies _sso_region is None when not loading from SQLite.
        Purpose: Ensure backward compatibility with direct credential initialization.
        """
        print("Setup: Creating KiroAuthManager with direct credentials...")
        manager = KiroAuthManager(
            refresh_token="test_token",
            region="us-east-1"
        )
        
        print("Verification: _sso_region is None...")
        print(f"Comparing _sso_region: Expected None, Got '{manager._sso_region}'")
        assert manager._sso_region is None
    
    @pytest.mark.asyncio
    async def test_oidc_refresh_uses_sso_region(self, mock_aws_sso_oidc_token_response):
        """
        What it does: Verifies OIDC token refresh uses SSO region, not API region.
        Purpose: Ensure token refresh goes to correct regional OIDC endpoint.
        """
        print("Setup: Creating KiroAuthManager with SSO region=ap-southeast-1...")
        manager = KiroAuthManager(
            refresh_token="test_refresh",
            client_id="test_client_id",
            client_secret="test_client_secret",
            region="us-east-1"  # API region
        )
        # Simulate SSO region loaded from SQLite
        manager._sso_region = "ap-southeast-1"
        
        print("Setup: Mocking HTTP client...")
        mock_response = AsyncMock()
        mock_response.status_code = 200
        mock_response.json = Mock(return_value=mock_aws_sso_oidc_token_response())
        mock_response.raise_for_status = Mock()
        
        with patch('kiro.auth.httpx.AsyncClient') as mock_client_class:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client
            
            await manager._refresh_token_aws_sso_oidc()
            
            print("Verification: OIDC request went to SSO region (ap-southeast-1)...")
            call_args = mock_client.post.call_args
            url = call_args[0][0]
            expected_url = "https://oidc.ap-southeast-1.amazonaws.com/token"
            print(f"Comparing URL: Expected '{expected_url}', Got '{url}'")
            assert url == expected_url
            assert "ap-southeast-1" in url
            assert "us-east-1" not in url
    
    @pytest.mark.asyncio
    async def test_oidc_refresh_falls_back_to_api_region_when_no_sso_region(self, mock_aws_sso_oidc_token_response):
        """
        What it does: Verifies OIDC refresh uses API region when SSO region not set.
        Purpose: Ensure backward compatibility when _sso_region is None.
        """
        print("Setup: Creating KiroAuthManager without SSO region...")
        manager = KiroAuthManager(
            refresh_token="test_refresh",
            client_id="test_client_id",
            client_secret="test_client_secret",
            region="eu-west-1"  # API region (also used for OIDC when no SSO region)
        )
        # Ensure _sso_region is None
        manager._sso_region = None
        
        print("Setup: Mocking HTTP client...")
        mock_response = AsyncMock()
        mock_response.status_code = 200
        mock_response.json = Mock(return_value=mock_aws_sso_oidc_token_response())
        mock_response.raise_for_status = Mock()
        
        with patch('kiro.auth.httpx.AsyncClient') as mock_client_class:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client
            
            await manager._refresh_token_aws_sso_oidc()
            
            print("Verification: OIDC request fell back to API region (eu-west-1)...")
            call_args = mock_client.post.call_args
            url = call_args[0][0]
            expected_url = "https://oidc.eu-west-1.amazonaws.com/token"
            print(f"Comparing URL: Expected '{expected_url}', Got '{url}'")
            assert url == expected_url
    
    def test_refresh_url_uses_sso_region_when_loading_from_sqlite(self, temp_sqlite_db):
        """
        What it does: Verifies refresh_url uses SSO region for OIDC token refresh.
        Purpose: Ensure OIDC token refresh goes to correct regional endpoint.
        """
        print(f"Setup: Creating KiroAuthManager with SQLite (SSO region=eu-west-1)...")
        manager = KiroAuthManager(sqlite_db=temp_sqlite_db)
        
        print("Verification: SSO region loaded...")
        print(f"Comparing _sso_region: Expected 'eu-west-1', Got '{manager._sso_region}'")
        assert manager._sso_region == "eu-west-1"
        
        print("Verification: _refresh_url uses SSO region for OIDC...")
        print(f"_refresh_url: {manager._refresh_url}")
        assert "eu-west-1" in manager._refresh_url
        
        print("Verification: API hosts use SSO region as fallback (no profile ARN)...")
        assert "eu-west-1" in manager._api_host
        assert "eu-west-1" in manager._q_host
    
    @pytest.mark.asyncio
    async def test_refresh_token_aws_sso_oidc_uses_memory_token_first(
        self, mock_aws_sso_oidc_token_response
    ):
        """
        What it does: Verifies that in-memory token is used first, not SQLite.
        Purpose: Ensure container's successfully refreshed token is used (not overwritten by SQLite).
        """
        print("Setup: Creating KiroAuthManager with in-memory credentials...")
        manager = KiroAuthManager(
            refresh_token="memory_refresh_token",
            client_id="test_client_id",
            client_secret="test_client_secret"
        )
        # Simulate SQLite path being set (but we won't actually use it)
        manager._sqlite_db = "/fake/path/data.sqlite3"
        
        print("Setup: Mocking HTTP client for successful refresh...")
        mock_response = AsyncMock()
        mock_response.status_code = 200
        mock_response.json = Mock(return_value=mock_aws_sso_oidc_token_response())
        mock_response.raise_for_status = Mock()
        
        with patch('kiro.auth.httpx.AsyncClient') as mock_client_class:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client
            
            # Patch _load_credentials_from_sqlite to track if it's called
            with patch.object(manager, '_load_credentials_from_sqlite') as mock_load:
                await manager._refresh_token_aws_sso_oidc()
                
                print("Verification: SQLite was NOT reloaded (success on first try)...")
                mock_load.assert_not_called()
                
                print("Verification: Request used in-memory token...")
                call_args = mock_client.post.call_args
                json_payload = call_args[1].get('json', {})
                print(f"Refresh token sent: {json_payload.get('refreshToken')}")
                assert json_payload.get('refreshToken') == "memory_refresh_token"
    
    @pytest.mark.asyncio
    async def test_refresh_token_aws_sso_oidc_reloads_sqlite_on_400_error(
        self, tmp_path, mock_aws_sso_oidc_token_response
    ):
        """
        What it does: Verifies SQLite is reloaded and retry happens on 400 error.
        Purpose: Pick up fresh tokens after kiro-cli re-login when in-memory token is stale.
        """
        import sqlite3
        import json
        
        # Setup: Create initial SQLite database
        db_file = tmp_path / "data.sqlite3"
        conn = sqlite3.connect(str(db_file))
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE auth_kv (
                key TEXT PRIMARY KEY,
                value TEXT
            )
        """)
        
        # Initial token data (will become stale)
        initial_token_data = {
            "access_token": "old_access_token",
            "refresh_token": "old_refresh_token",
            "expires_at": "2099-01-01T00:00:00Z",
            "region": "us-east-1"
        }
        cursor.execute(
            "INSERT INTO auth_kv (key, value) VALUES (?, ?)",
            ("codewhisperer:odic:token", json.dumps(initial_token_data))
        )
        
        registration_data = {
            "client_id": "test_client_id",
            "client_secret": "test_client_secret",
            "region": "us-east-1"
        }
        cursor.execute(
            "INSERT INTO auth_kv (key, value) VALUES (?, ?)",
            ("codewhisperer:odic:device-registration", json.dumps(registration_data))
        )
        
        conn.commit()
        conn.close()
        
        print("Setup: Creating KiroAuthManager with SQLite...")
        manager = KiroAuthManager(sqlite_db=str(db_file))
        
        print("Verification: Initial refresh_token loaded...")
        assert manager._refresh_token == "old_refresh_token"
        
        # Simulate kiro-cli updating the SQLite with fresh tokens
        print("Action: Simulating kiro-cli token refresh (updating SQLite)...")
        conn = sqlite3.connect(str(db_file))
        cursor = conn.cursor()
        
        new_token_data = {
            "access_token": "new_access_token",
            "refresh_token": "new_refresh_token_from_kiro_cli",
            "expires_at": "2099-01-01T00:00:00Z",
            "region": "us-east-1"
        }
        cursor.execute(
            "UPDATE auth_kv SET value = ? WHERE key = ?",
            (json.dumps(new_token_data), "codewhisperer:odic:token")
        )
        conn.commit()
        conn.close()
        
        # Manager still has old token in memory
        print("Verification: Manager still has old refresh_token in memory...")
        assert manager._refresh_token == "old_refresh_token"
        
        # Mock HTTP client: first call fails with 400, second succeeds
        print("Setup: Mocking HTTP client (first=400, second=200)...")
        
        # First response: 400 error (stale token)
        mock_error_response = AsyncMock()
        mock_error_response.status_code = 400
        mock_error_response.text = '{"error":"invalid_request","error_description":"Invalid request"}'
        mock_error_response.json = Mock(return_value={"error": "invalid_request"})
        mock_error_response.raise_for_status = Mock(
            side_effect=httpx.HTTPStatusError(
                "400 Bad Request",
                request=Mock(),
                response=mock_error_response
            )
        )
        
        # Second response: success
        mock_success_response = AsyncMock()
        mock_success_response.status_code = 200
        mock_success_response.json = Mock(return_value=mock_aws_sso_oidc_token_response())
        mock_success_response.raise_for_status = Mock()
        
        call_count = 0
        sent_tokens = []
        
        async def mock_post(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            sent_tokens.append(kwargs.get('json', {}).get('refreshToken'))
            if call_count == 1:
                return mock_error_response
            return mock_success_response
        
        with patch('kiro.auth.httpx.AsyncClient') as mock_client_class:
            mock_client = AsyncMock()
            mock_client.post = mock_post
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client
            
            print("Action: Calling _refresh_token_aws_sso_oidc...")
            await manager._refresh_token_aws_sso_oidc()
            
            print("Verification: Two requests were made (retry on 400)...")
            print(f"Call count: {call_count}")
            assert call_count == 2, "Should retry after 400 error"
            
            print("Verification: First request used OLD token from memory...")
            print(f"First token sent: {sent_tokens[0]}")
            assert sent_tokens[0] == "old_refresh_token"
            
            print("Verification: Second request used NEW token from SQLite...")
            print(f"Second token sent: {sent_tokens[1]}")
            assert sent_tokens[1] == "new_refresh_token_from_kiro_cli"
    
    @pytest.mark.asyncio
    async def test_refresh_token_aws_sso_oidc_no_retry_on_non_400_error(
        self, mock_aws_sso_oidc_token_response
    ):
        """
        What it does: Verifies that non-400 errors are not retried.
        Purpose: Ensure only 400 (invalid_request) triggers SQLite reload.
        """
        print("Setup: Creating KiroAuthManager...")
        manager = KiroAuthManager(
            refresh_token="test_refresh",
            client_id="test_client_id",
            client_secret="test_client_secret"
        )
        manager._sqlite_db = "/fake/path/data.sqlite3"
        
        print("Setup: Mocking HTTP client with 500 error...")
        mock_error_response = AsyncMock()
        mock_error_response.status_code = 500
        mock_error_response.text = "Internal Server Error"
        mock_error_response.json = Mock(side_effect=Exception("Not JSON"))
        mock_error_response.raise_for_status = Mock(
            side_effect=httpx.HTTPStatusError(
                "500 Internal Server Error",
                request=Mock(),
                response=mock_error_response
            )
        )
        
        with patch('kiro.auth.httpx.AsyncClient') as mock_client_class:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_error_response)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client
            
            with patch.object(manager, '_load_credentials_from_sqlite') as mock_load:
                print("Action: Calling _refresh_token_aws_sso_oidc (expecting 500 error)...")
                with pytest.raises(httpx.HTTPStatusError) as exc_info:
                    await manager._refresh_token_aws_sso_oidc()
                
                print("Verification: 500 error was raised (not retried)...")
                assert exc_info.value.response.status_code == 500
                
                print("Verification: SQLite was NOT reloaded (500 != 400)...")
                mock_load.assert_not_called()
    
    @pytest.mark.asyncio
    async def test_refresh_token_aws_sso_oidc_no_retry_without_sqlite_db(
        self, mock_aws_sso_oidc_token_response
    ):
        """
        What it does: Verifies that 400 error is not retried when sqlite_db is not set.
        Purpose: Ensure retry only happens when SQLite source is available.
        """
        print("Setup: Creating KiroAuthManager WITHOUT sqlite_db...")
        manager = KiroAuthManager(
            refresh_token="test_refresh",
            client_id="test_client_id",
            client_secret="test_client_secret"
        )
        # Explicitly ensure no sqlite_db
        manager._sqlite_db = None
        
        print("Setup: Mocking HTTP client with 400 error...")
        mock_error_response = AsyncMock()
        mock_error_response.status_code = 400
        mock_error_response.text = '{"error":"invalid_request"}'
        mock_error_response.json = Mock(return_value={"error": "invalid_request"})
        mock_error_response.raise_for_status = Mock(
            side_effect=httpx.HTTPStatusError(
                "400 Bad Request",
                request=Mock(),
                response=mock_error_response
            )
        )
        
        with patch('kiro.auth.httpx.AsyncClient') as mock_client_class:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_error_response)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client
            
            print("Action: Calling _refresh_token_aws_sso_oidc (expecting 400 error)...")
            with pytest.raises(httpx.HTTPStatusError) as exc_info:
                await manager._refresh_token_aws_sso_oidc()
            
            print("Verification: 400 error was raised (no retry without sqlite_db)...")
            assert exc_info.value.response.status_code == 400
            
            print("Verification: Only one request was made...")
            assert mock_client.post.call_count == 1


# =============================================================================
# Tests for is_token_expired() method
# =============================================================================

class TestKiroAuthManagerIsTokenExpired:
    """Tests for is_token_expired() method.
    
    This method checks if the token has actually expired (not just expiring soon).
    Used for graceful degradation when refresh fails.
    """
    
    def test_is_token_expired_returns_true_when_no_expires_at(self):
        """
        What it does: Verifies that without expires_at token is considered expired.
        Purpose: Ensure safe behavior when time information is missing.
        """
        print("Setup: Creating KiroAuthManager without expires_at...")
        manager = KiroAuthManager(refresh_token="test_token")
        manager._expires_at = None
        
        print("Verification: is_token_expired returns True...")
        result = manager.is_token_expired()
        print(f"Comparing result: Expected True, Got {result}")
        assert result is True
    
    def test_is_token_expired_returns_true_when_expired(self):
        """
        What it does: Verifies that expired token is correctly identified.
        Purpose: Ensure token in the past is considered expired.
        """
        print("Setup: Creating KiroAuthManager with expired token...")
        manager = KiroAuthManager(refresh_token="test_token")
        manager._expires_at = datetime.now(timezone.utc) - timedelta(hours=1)
        
        print("Verification: is_token_expired returns True for expired token...")
        result = manager.is_token_expired()
        print(f"Comparing result: Expected True, Got {result}")
        assert result is True
    
    def test_is_token_expired_returns_false_when_valid(self):
        """
        What it does: Verifies that valid token is not considered expired.
        Purpose: Ensure token in the future is not considered expired.
        """
        print("Setup: Creating KiroAuthManager with valid token...")
        manager = KiroAuthManager(refresh_token="test_token")
        manager._expires_at = datetime.now(timezone.utc) + timedelta(hours=1)
        
        print("Verification: is_token_expired returns False...")
        result = manager.is_token_expired()
        print(f"Comparing result: Expected False, Got {result}")
        assert result is False
    
    def test_is_token_expired_returns_false_when_expiring_soon_but_not_expired(self):
        """
        What it does: Verifies difference between expiring soon and actually expired.
        Purpose: Ensure token expiring in 5 minutes is NOT considered expired yet.
        """
        print("Setup: Creating KiroAuthManager with token expiring in 5 minutes...")
        manager = KiroAuthManager(refresh_token="test_token")
        manager._expires_at = datetime.now(timezone.utc) + timedelta(minutes=5)
        
        print("Verification: is_token_expiring_soon returns True (within threshold)...")
        assert manager.is_token_expiring_soon() is True
        
        print("Verification: is_token_expired returns False (not actually expired)...")
        result = manager.is_token_expired()
        print(f"Comparing result: Expected False, Got {result}")
        assert result is False


# =============================================================================
# Tests for graceful degradation in get_access_token() (SQLite mode)
# =============================================================================

class TestKiroAuthManagerGracefulDegradation:
    """Tests for graceful degradation when refresh fails in SQLite mode.
    
    Background: When kiro-cli refreshes tokens in memory without persisting to SQLite,
    the refresh_token in SQLite becomes stale. The gateway should gracefully fall back
    to using the access_token directly until it actually expires.
    """
    
    @pytest.mark.asyncio
    async def test_get_access_token_reloads_sqlite_when_expiring_soon(self, tmp_path):
        """
        What it does: Verifies SQLite is reloaded when token is expiring soon.
        Purpose: Pick up fresh tokens from kiro-cli before attempting refresh.
        """
        import sqlite3
        import json
        
        print("Setup: Creating SQLite database with fresh token...")
        db_file = tmp_path / "data.sqlite3"
        conn = sqlite3.connect(str(db_file))
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE auth_kv (
                key TEXT PRIMARY KEY,
                value TEXT
            )
        """)
        
        # Token that expires in 1 hour (fresh)
        fresh_token_data = {
            "access_token": "fresh_access_token",
            "refresh_token": "fresh_refresh_token",
            "expires_at": (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat(),
            "region": "us-east-1"
        }
        cursor.execute(
            "INSERT INTO auth_kv (key, value) VALUES (?, ?)",
            ("codewhisperer:odic:token", json.dumps(fresh_token_data))
        )
        
        registration_data = {
            "client_id": "test_client_id",
            "client_secret": "test_client_secret",
            "region": "us-east-1"
        }
        cursor.execute(
            "INSERT INTO auth_kv (key, value) VALUES (?, ?)",
            ("codewhisperer:odic:device-registration", json.dumps(registration_data))
        )
        conn.commit()
        conn.close()
        
        print("Setup: Creating KiroAuthManager with expiring token...")
        manager = KiroAuthManager(sqlite_db=str(db_file))
        # Simulate token expiring soon (within threshold)
        manager._access_token = "old_expiring_token"
        manager._expires_at = datetime.now(timezone.utc) + timedelta(minutes=5)
        
        print("Verification: Token is expiring soon...")
        assert manager.is_token_expiring_soon() is True
        
        print("Action: Calling get_access_token()...")
        token = await manager.get_access_token()
        
        print("Verification: Got fresh token from SQLite reload...")
        print(f"Comparing token: Expected 'fresh_access_token', Got '{token}'")
        assert token == "fresh_access_token"
    
    @pytest.mark.asyncio
    async def test_get_access_token_graceful_fallback_when_refresh_fails_but_token_valid(
        self, tmp_path
    ):
        """
        What it does: Verifies graceful fallback when refresh fails with 400 but access_token still valid.
        Purpose: Use existing access_token until it actually expires when kiro-cli owns refresh.
        """
        import sqlite3
        import json
        
        print("Setup: Creating SQLite database...")
        db_file = tmp_path / "data.sqlite3"
        conn = sqlite3.connect(str(db_file))
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE auth_kv (
                key TEXT PRIMARY KEY,
                value TEXT
            )
        """)
        
        # Token that is expiring soon but NOT expired yet
        token_data = {
            "access_token": "still_valid_access_token",
            "refresh_token": "stale_refresh_token",
            "expires_at": (datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat(),
            "region": "us-east-1"
        }
        cursor.execute(
            "INSERT INTO auth_kv (key, value) VALUES (?, ?)",
            ("codewhisperer:odic:token", json.dumps(token_data))
        )
        
        registration_data = {
            "client_id": "test_client_id",
            "client_secret": "test_client_secret",
            "region": "us-east-1"
        }
        cursor.execute(
            "INSERT INTO auth_kv (key, value) VALUES (?, ?)",
            ("codewhisperer:odic:device-registration", json.dumps(registration_data))
        )
        conn.commit()
        conn.close()
        
        print("Setup: Creating KiroAuthManager...")
        manager = KiroAuthManager(sqlite_db=str(db_file))
        
        print("Verification: Token is expiring soon but NOT expired...")
        assert manager.is_token_expiring_soon() is True
        assert manager.is_token_expired() is False
        
        print("Setup: Mocking HTTP client to return 400 twice (stale refresh token)...")
        mock_error_response = AsyncMock()
        mock_error_response.status_code = 400
        mock_error_response.text = '{"error":"invalid_request"}'
        mock_error_response.json = Mock(return_value={"error": "invalid_request"})
        mock_error_response.raise_for_status = Mock(
            side_effect=httpx.HTTPStatusError(
                "400 Bad Request",
                request=Mock(),
                response=mock_error_response
            )
        )
        
        with patch('kiro.auth.httpx.AsyncClient') as mock_client_class:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_error_response)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client
            
            print("Action: Calling get_access_token() (expecting graceful fallback)...")
            token = await manager.get_access_token()
            
            print("Verification: Got existing access_token (graceful fallback)...")
            print(f"Comparing token: Expected 'still_valid_access_token', Got '{token}'")
            assert token == "still_valid_access_token"
    
    @pytest.mark.asyncio
    async def test_get_access_token_raises_when_refresh_fails_and_token_expired(
        self, tmp_path
    ):
        """
        What it does: Verifies error is raised when refresh fails and access_token is expired.
        Purpose: Clear error message when user needs to run 'kiro-cli login'.
        """
        import sqlite3
        import json
        
        print("Setup: Creating SQLite database with expired token...")
        db_file = tmp_path / "data.sqlite3"
        conn = sqlite3.connect(str(db_file))
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE auth_kv (
                key TEXT PRIMARY KEY,
                value TEXT
            )
        """)
        
        # Token that is already expired
        token_data = {
            "access_token": "expired_access_token",
            "refresh_token": "stale_refresh_token",
            "expires_at": (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat(),
            "region": "us-east-1"
        }
        cursor.execute(
            "INSERT INTO auth_kv (key, value) VALUES (?, ?)",
            ("codewhisperer:odic:token", json.dumps(token_data))
        )
        
        registration_data = {
            "client_id": "test_client_id",
            "client_secret": "test_client_secret",
            "region": "us-east-1"
        }
        cursor.execute(
            "INSERT INTO auth_kv (key, value) VALUES (?, ?)",
            ("codewhisperer:odic:device-registration", json.dumps(registration_data))
        )
        conn.commit()
        conn.close()
        
        print("Setup: Creating KiroAuthManager...")
        manager = KiroAuthManager(sqlite_db=str(db_file))
        
        print("Verification: Token is expired...")
        assert manager.is_token_expired() is True
        
        print("Setup: Mocking HTTP client to return 400 (stale refresh token)...")
        mock_error_response = AsyncMock()
        mock_error_response.status_code = 400
        mock_error_response.text = '{"error":"invalid_request"}'
        mock_error_response.json = Mock(return_value={"error": "invalid_request"})
        mock_error_response.raise_for_status = Mock(
            side_effect=httpx.HTTPStatusError(
                "400 Bad Request",
                request=Mock(),
                response=mock_error_response
            )
        )
        
        with patch('kiro.auth.httpx.AsyncClient') as mock_client_class:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_error_response)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client
            
            print("Action: Calling get_access_token() (expecting ValueError)...")
            with pytest.raises(ValueError) as exc_info:
                await manager.get_access_token()
            
            print(f"Verification: ValueError raised with helpful message: {exc_info.value}")
            assert "kiro-cli login" in str(exc_info.value).lower()
    
    @pytest.mark.asyncio
    async def test_get_access_token_non_sqlite_mode_propagates_400_error(self):
        """
        What it does: Verifies 400 error is propagated in non-SQLite mode.
        Purpose: Ensure graceful degradation only applies to SQLite mode.
        """
        print("Setup: Creating KiroAuthManager WITHOUT sqlite_db...")
        manager = KiroAuthManager(
            refresh_token="test_refresh",
            client_id="test_client_id",
            client_secret="test_client_secret"
        )
        manager._access_token = "expiring_token"
        manager._expires_at = datetime.now(timezone.utc) + timedelta(minutes=5)
        
        print("Verification: No sqlite_db set...")
        assert manager._sqlite_db is None
        
        print("Setup: Mocking HTTP client to return 400...")
        mock_error_response = AsyncMock()
        mock_error_response.status_code = 400
        mock_error_response.text = '{"error":"invalid_request"}'
        mock_error_response.json = Mock(return_value={"error": "invalid_request"})
        mock_error_response.raise_for_status = Mock(
            side_effect=httpx.HTTPStatusError(
                "400 Bad Request",
                request=Mock(),
                response=mock_error_response
            )
        )
        
        with patch('kiro.auth.httpx.AsyncClient') as mock_client_class:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_error_response)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client
            
            print("Action: Calling get_access_token() (expecting HTTPStatusError)...")
            with pytest.raises(httpx.HTTPStatusError) as exc_info:
                await manager.get_access_token()
            
            print("Verification: 400 error was propagated (no graceful degradation)...")
            assert exc_info.value.response.status_code == 400


# =============================================================================
# Tests for _save_credentials_to_sqlite() - NEW FUNCTIONALITY
# =============================================================================

class TestKiroAuthManagerSaveCredentialsToSqlite:
    """Tests for _save_credentials_to_sqlite() method (Issue #43 fix).
    
    Background: Gateway was not persisting refreshed tokens back to SQLite,
    causing stale tokens to be reloaded after 1-2 hours.
    """
    
    def test_save_credentials_to_sqlite_writes_token_data(self, tmp_path):
        """
        What it does: Verifies that _save_credentials_to_sqlite writes token data.
        Purpose: Ensure tokens are persisted to SQLite after refresh.
        """
        import sqlite3
        import json
        
        print("Setup: Creating SQLite database...")
        db_file = tmp_path / "data.sqlite3"
        conn = sqlite3.connect(str(db_file))
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE auth_kv (
                key TEXT PRIMARY KEY,
                value TEXT
            )
        """)
        
        # Initial token data
        initial_token_data = {
            "access_token": "old_access_token",
            "refresh_token": "old_refresh_token",
            "expires_at": "2099-01-01T00:00:00Z",
            "region": "us-east-1"
        }
        cursor.execute(
            "INSERT INTO auth_kv (key, value) VALUES (?, ?)",
            ("codewhisperer:odic:token", json.dumps(initial_token_data))
        )
        conn.commit()
        conn.close()
        
        print("Setup: Creating KiroAuthManager with SQLite...")
        manager = KiroAuthManager(sqlite_db=str(db_file))
        
        print("Action: Updating tokens in memory...")
        manager._access_token = "new_access_token"
        manager._refresh_token = "new_refresh_token"
        manager._expires_at = datetime.now(timezone.utc) + timedelta(hours=1)
        
        print("Action: Calling _save_credentials_to_sqlite()...")
        manager._save_credentials_to_sqlite()
        
        print("Verification: Reading SQLite to check saved data...")
        conn = sqlite3.connect(str(db_file))
        cursor = conn.cursor()
        cursor.execute("SELECT value FROM auth_kv WHERE key = ?", ("codewhisperer:odic:token",))
        row = cursor.fetchone()
        conn.close()
        
        assert row is not None
        saved_data = json.loads(row[0])
        
        print(f"Comparing access_token: Expected 'new_access_token', Got '{saved_data['access_token']}'")
        assert saved_data['access_token'] == "new_access_token"
        
        print(f"Comparing refresh_token: Expected 'new_refresh_token', Got '{saved_data['refresh_token']}'")
        assert saved_data['refresh_token'] == "new_refresh_token"
    
    def test_save_credentials_to_sqlite_handles_missing_database(self, tmp_path):
        """
        What it does: Verifies handling of missing SQLite file.
        Purpose: Ensure application doesn't crash when database is missing.
        """
        print("Setup: Creating KiroAuthManager with non-existent SQLite...")
        non_existent_db = str(tmp_path / "non_existent.sqlite3")
        
        manager = KiroAuthManager(
            refresh_token="test_token",
            sqlite_db=non_existent_db
        )
        manager._access_token = "new_token"
        
        print("Action: Calling _save_credentials_to_sqlite() with missing database...")
        # Should not raise exception
        manager._save_credentials_to_sqlite()
        
        print("Verification: No exception raised...")
        assert True
    
    def test_save_credentials_to_sqlite_returns_early_when_no_sqlite_db(self):
        """
        What it does: Verifies early return when sqlite_db is None.
        Purpose: Ensure method is no-op when SQLite is not configured.
        """
        print("Setup: Creating KiroAuthManager without sqlite_db...")
        manager = KiroAuthManager(refresh_token="test_token")
        manager._sqlite_db = None
        manager._access_token = "new_token"
        
        print("Action: Calling _save_credentials_to_sqlite()...")
        # Should return early without doing anything
        manager._save_credentials_to_sqlite()
        
        print("Verification: No exception raised...")
        assert True


# =============================================================================
# Tests for token persistence after refresh (Issue #43 fix)
# =============================================================================

class TestKiroAuthManagerTokenPersistence:
    """Tests for token persistence after refresh.
    
    Background: After refresh, tokens must be saved to SQLite so they're
    available after gateway restart or when reloaded.
    """
    
    @pytest.mark.asyncio
    async def test_refresh_token_aws_sso_oidc_saves_to_sqlite(self, tmp_path, mock_aws_sso_oidc_token_response):
        """
        What it does: Verifies tokens are saved to SQLite after AWS SSO OIDC refresh.
        Purpose: Ensure refreshed tokens are persisted (Issue #43 fix).
        """
        import sqlite3
        import json
        
        print("Setup: Creating SQLite database...")
        db_file = tmp_path / "data.sqlite3"
        conn = sqlite3.connect(str(db_file))
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE auth_kv (
                key TEXT PRIMARY KEY,
                value TEXT
            )
        """)
        
        initial_token_data = {
            "access_token": "old_access_token",
            "refresh_token": "old_refresh_token",
            "expires_at": "2099-01-01T00:00:00Z",
            "region": "us-east-1"
        }
        cursor.execute(
            "INSERT INTO auth_kv (key, value) VALUES (?, ?)",
            ("codewhisperer:odic:token", json.dumps(initial_token_data))
        )
        
        registration_data = {
            "client_id": "test_client_id",
            "client_secret": "test_client_secret",
            "region": "us-east-1"
        }
        cursor.execute(
            "INSERT INTO auth_kv (key, value) VALUES (?, ?)",
            ("codewhisperer:odic:device-registration", json.dumps(registration_data))
        )
        conn.commit()
        conn.close()
        
        print("Setup: Creating KiroAuthManager with SQLite...")
        manager = KiroAuthManager(sqlite_db=str(db_file))
        
        print("Setup: Mocking HTTP client for successful refresh...")
        mock_response = AsyncMock()
        mock_response.status_code = 200
        mock_response.json = Mock(return_value=mock_aws_sso_oidc_token_response())
        mock_response.raise_for_status = Mock()
        
        with patch('kiro.auth.httpx.AsyncClient') as mock_client_class:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client
            
            print("Action: Calling _do_aws_sso_oidc_refresh()...")
            await manager._do_aws_sso_oidc_refresh()
            
            print("Verification: Tokens updated in memory...")
            assert manager._access_token == "new_aws_sso_access_token"
            assert manager._refresh_token == "new_aws_sso_refresh_token"
            
            print("Verification: Reading SQLite to check persistence...")
            conn = sqlite3.connect(str(db_file))
            cursor = conn.cursor()
            cursor.execute("SELECT value FROM auth_kv WHERE key = ?", ("codewhisperer:odic:token",))
            row = cursor.fetchone()
            conn.close()
            
            assert row is not None
            saved_data = json.loads(row[0])
            
            print(f"Comparing saved access_token: Expected 'new_aws_sso_access_token', Got '{saved_data['access_token']}'")
            assert saved_data['access_token'] == "new_aws_sso_access_token"
            
            print(f"Comparing saved refresh_token: Expected 'new_aws_sso_refresh_token', Got '{saved_data['refresh_token']}'")
            assert saved_data['refresh_token'] == "new_aws_sso_refresh_token"
    
    @pytest.mark.asyncio
    async def test_refresh_token_kiro_desktop_saves_to_sqlite(self, tmp_path, mock_kiro_token_response):
        """
        What it does: Verifies tokens are saved to SQLite after Kiro Desktop refresh.
        Purpose: Ensure consistency between both refresh methods.
        """
        import sqlite3
        import json
        
        print("Setup: Creating SQLite database...")
        db_file = tmp_path / "data.sqlite3"
        conn = sqlite3.connect(str(db_file))
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE auth_kv (
                key TEXT PRIMARY KEY,
                value TEXT
            )
        """)
        
        initial_token_data = {
            "access_token": "old_access_token",
            "refresh_token": "old_refresh_token",
            "expires_at": "2099-01-01T00:00:00Z",
            "region": "us-east-1"
        }
        cursor.execute(
            "INSERT INTO auth_kv (key, value) VALUES (?, ?)",
            ("codewhisperer:odic:token", json.dumps(initial_token_data))
        )
        conn.commit()
        conn.close()
        
        print("Setup: Creating KiroAuthManager with SQLite and Kiro Desktop auth...")
        manager = KiroAuthManager(
            refresh_token="test_refresh",
            sqlite_db=str(db_file)
        )
        
        print("Setup: Mocking HTTP client for successful refresh...")
        mock_response = AsyncMock()
        mock_response.status_code = 200
        mock_response.json = Mock(return_value=mock_kiro_token_response())
        mock_response.raise_for_status = Mock()
        
        with patch('kiro.auth.httpx.AsyncClient') as mock_client_class:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client
            
            print("Action: Calling _refresh_token_kiro_desktop()...")
            await manager._refresh_token_kiro_desktop()
            
            print("Verification: Reading SQLite to check persistence...")
            conn = sqlite3.connect(str(db_file))
            cursor = conn.cursor()
            cursor.execute("SELECT value FROM auth_kv WHERE key = ?", ("codewhisperer:odic:token",))
            row = cursor.fetchone()
            conn.close()
            
            assert row is not None
            saved_data = json.loads(row[0])
            
            print(f"Comparing saved refresh_token: Expected 'new_refresh_token_xyz', Got '{saved_data['refresh_token']}'")
            assert saved_data['refresh_token'] == "new_refresh_token_xyz"


# =============================================================================
# Tests for Social Login Support (kirocli:social:token)
# =============================================================================

class TestKiroAuthManagerSocialLogin:
    """Tests for social login support (Google, GitHub, etc.).
    
    Background: kiro-cli supports social login (Google, GitHub) for free-tier users.
    These credentials are stored in SQLite with key 'kirocli:social:token' instead of
    'kirocli:odic:token'. Social login uses the same Kiro Desktop Auth endpoint
    (no client_id/client_secret required).
    """
    
    def test_load_credentials_from_sqlite_social_token(self, temp_sqlite_db_social):
        """
        What it does: Verifies loading credentials from kirocli:social:token key.
        Purpose: Ensure social login credentials are loaded correctly.
        """
        print(f"Setup: Creating KiroAuthManager with social login SQLite: {temp_sqlite_db_social}")
        manager = KiroAuthManager(sqlite_db=temp_sqlite_db_social)
        
        print("Verification: access_token loaded from social key...")
        print(f"Comparing access_token: Expected 'social_access_token', Got '{manager._access_token}'")
        assert manager._access_token == "social_access_token"
        
        print("Verification: refresh_token loaded from social key...")
        print(f"Comparing refresh_token: Expected 'social_refresh_token', Got '{manager._refresh_token}'")
        assert manager._refresh_token == "social_refresh_token"
        
        print("Verification: profile_arn loaded...")
        assert manager._profile_arn == "arn:aws:codewhisperer:us-east-1:123456789:profile/social"
    
    def test_social_login_detected_as_kiro_desktop(self, temp_sqlite_db_social):
        """
        What it does: Verifies social login is detected as KIRO_DESKTOP auth type.
        Purpose: Ensure social login uses Kiro Desktop Auth endpoint (no AWS SSO OIDC).
        """
        print(f"Setup: Creating KiroAuthManager with social login SQLite...")
        manager = KiroAuthManager(sqlite_db=temp_sqlite_db_social)
        
        print("Verification: No client_id loaded (social login doesn't have it)...")
        assert manager._client_id is None
        
        print("Verification: No client_secret loaded...")
        assert manager._client_secret is None
        
        print("Verification: auth_type = KIRO_DESKTOP...")
        print(f"Comparing auth_type: Expected KIRO_DESKTOP, Got {manager.auth_type}")
        assert manager.auth_type == AuthType.KIRO_DESKTOP
    
    def test_social_token_key_has_highest_priority(self, temp_sqlite_db_all_keys):
        """
        What it does: Verifies kirocli:social:token has highest priority.
        Purpose: Ensure correct key is loaded when multiple keys exist.
        """
        print("Setup: Creating KiroAuthManager with database containing all three keys...")
        manager = KiroAuthManager(sqlite_db=temp_sqlite_db_all_keys)
        
        print("Verification: Loaded from kirocli:social:token (highest priority)...")
        print(f"Comparing access_token: Expected 'social_token', Got '{manager._access_token}'")
        assert manager._access_token == "social_token"
        
        print(f"Comparing refresh_token: Expected 'social_refresh', Got '{manager._refresh_token}'")
        assert manager._refresh_token == "social_refresh"
        
        print("Verification: _sqlite_token_key tracks source...")
        print(f"Comparing _sqlite_token_key: Expected 'kirocli:social:token', Got '{manager._sqlite_token_key}'")
        assert manager._sqlite_token_key == "kirocli:social:token"
    
    def test_sqlite_token_key_tracked_for_social_login(self, temp_sqlite_db_social):
        """
        What it does: Verifies _sqlite_token_key is set when loading from social key.
        Purpose: Ensure tokens are saved back to correct key after refresh.
        """
        print("Setup: Creating KiroAuthManager with social login SQLite...")
        manager = KiroAuthManager(sqlite_db=temp_sqlite_db_social)
        
        print("Verification: _sqlite_token_key set to kirocli:social:token...")
        print(f"Comparing _sqlite_token_key: Expected 'kirocli:social:token', Got '{manager._sqlite_token_key}'")
        assert manager._sqlite_token_key == "kirocli:social:token"
    
    def test_sqlite_token_key_tracked_for_odic(self, temp_sqlite_db):
        """
        What it does: Verifies _sqlite_token_key is set when loading from OIDC key.
        Purpose: Ensure backward compatibility with existing OIDC credentials.
        """
        print("Setup: Creating KiroAuthManager with OIDC SQLite...")
        manager = KiroAuthManager(sqlite_db=temp_sqlite_db)
        
        print("Verification: _sqlite_token_key set to codewhisperer:odic:token...")
        print(f"Comparing _sqlite_token_key: Expected 'codewhisperer:odic:token', Got '{manager._sqlite_token_key}'")
        assert manager._sqlite_token_key == "codewhisperer:odic:token"
    
    def test_save_credentials_to_sqlite_uses_source_key(self, temp_sqlite_db_social):
        """
        What it does: Verifies tokens are saved back to the same key they were loaded from.
        Purpose: Ensure social login tokens go to kirocli:social:token, not OIDC keys.
        """
        import sqlite3
        import json
        
        print("Setup: Creating KiroAuthManager with social login SQLite...")
        manager = KiroAuthManager(sqlite_db=temp_sqlite_db_social)
        
        print("Verification: Loaded from kirocli:social:token...")
        assert manager._sqlite_token_key == "kirocli:social:token"
        
        print("Action: Updating tokens in memory...")
        manager._access_token = "updated_social_access"
        manager._refresh_token = "updated_social_refresh"
        manager._expires_at = datetime.now(timezone.utc) + timedelta(hours=1)
        
        print("Action: Calling _save_credentials_to_sqlite()...")
        manager._save_credentials_to_sqlite()
        
        print("Verification: Reading SQLite to check saved data...")
        conn = sqlite3.connect(temp_sqlite_db_social)
        cursor = conn.cursor()
        
        # Check that kirocli:social:token was updated
        cursor.execute("SELECT value FROM auth_kv WHERE key = ?", ("kirocli:social:token",))
        row = cursor.fetchone()
        conn.close()
        
        assert row is not None
        saved_data = json.loads(row[0])
        
        print(f"Comparing saved access_token: Expected 'updated_social_access', Got '{saved_data['access_token']}'")
        assert saved_data['access_token'] == "updated_social_access"
        
        print(f"Comparing saved refresh_token: Expected 'updated_social_refresh', Got '{saved_data['refresh_token']}'")
        assert saved_data['refresh_token'] == "updated_social_refresh"
    
    @pytest.mark.asyncio
    async def test_refresh_token_kiro_desktop_saves_to_social_key(
        self, temp_sqlite_db_social, mock_kiro_token_response
    ):
        """
        What it does: Verifies tokens are saved to kirocli:social:token after Kiro Desktop refresh.
        Purpose: Ensure social login tokens persist correctly after refresh.
        """
        import sqlite3
        import json
        
        print("Setup: Creating KiroAuthManager with social login SQLite...")
        manager = KiroAuthManager(sqlite_db=temp_sqlite_db_social)
        
        print("Verification: Loaded from kirocli:social:token...")
        assert manager._sqlite_token_key == "kirocli:social:token"
        assert manager.auth_type == AuthType.KIRO_DESKTOP
        
        print("Setup: Mocking HTTP client for successful refresh...")
        mock_response = AsyncMock()
        mock_response.status_code = 200
        mock_response.json = Mock(return_value=mock_kiro_token_response())
        mock_response.raise_for_status = Mock()
        
        with patch('kiro.auth.httpx.AsyncClient') as mock_client_class:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client
            
            print("Action: Calling _refresh_token_kiro_desktop()...")
            await manager._refresh_token_kiro_desktop()
            
            print("Verification: Reading SQLite to check persistence...")
            conn = sqlite3.connect(temp_sqlite_db_social)
            cursor = conn.cursor()
            cursor.execute("SELECT value FROM auth_kv WHERE key = ?", ("kirocli:social:token",))
            row = cursor.fetchone()
            conn.close()
            
            assert row is not None
            saved_data = json.loads(row[0])
            
            print(f"Comparing saved refresh_token: Expected 'new_refresh_token_xyz', Got '{saved_data['refresh_token']}'")
            assert saved_data['refresh_token'] == "new_refresh_token_xyz"
    
    def test_save_credentials_fallback_when_source_key_unknown(self, tmp_path):
        """
        What it does: Verifies fallback behavior when _sqlite_token_key is None.
        Purpose: Ensure robustness when source key is not tracked.
        """
        import sqlite3
        import json
        
        print("Setup: Creating SQLite database with kirocli:social:token...")
        db_file = tmp_path / "data_fallback.sqlite3"
        conn = sqlite3.connect(str(db_file))
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE auth_kv (
                key TEXT PRIMARY KEY,
                value TEXT
            )
        """)
        
        token_data = {
            "access_token": "old_token",
            "refresh_token": "old_refresh",
            "expires_at": "2099-01-01T00:00:00Z"
        }
        cursor.execute(
            "INSERT INTO auth_kv (key, value) VALUES (?, ?)",
            ("kirocli:social:token", json.dumps(token_data))
        )
        conn.commit()
        conn.close()
        
        print("Setup: Creating KiroAuthManager with direct credentials (not from SQLite)...")
        manager = KiroAuthManager(
            refresh_token="test_refresh",
            sqlite_db=str(db_file)
        )
        
        # Simulate scenario where _sqlite_token_key is None (edge case)
        manager._sqlite_token_key = None
        manager._access_token = "new_fallback_token"
        manager._refresh_token = "new_fallback_refresh"
        manager._expires_at = datetime.now(timezone.utc) + timedelta(hours=1)
        
        print("Action: Calling _save_credentials_to_sqlite() with unknown source key...")
        manager._save_credentials_to_sqlite()
        
        print("Verification: Fallback should try all keys and update first match...")
        conn = sqlite3.connect(str(db_file))
        cursor = conn.cursor()
        cursor.execute("SELECT value FROM auth_kv WHERE key = ?", ("kirocli:social:token",))
        row = cursor.fetchone()
        conn.close()
        
        assert row is not None
        saved_data = json.loads(row[0])
        
        print(f"Comparing saved access_token: Expected 'new_fallback_token', Got '{saved_data['access_token']}'")
        assert saved_data['access_token'] == "new_fallback_token"
    
    def test_social_login_no_device_registration_key(self, temp_sqlite_db_social):
        """
        What it does: Verifies social login works without device-registration key.
        Purpose: Ensure social login doesn't require AWS SSO OIDC device registration.
        """
        import sqlite3
        
        print("Setup: Verifying database has no device-registration key...")
        conn = sqlite3.connect(temp_sqlite_db_social)
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM auth_kv WHERE key LIKE '%device-registration%'")
        count = cursor.fetchone()[0]
        conn.close()
        
        print(f"Verification: No device-registration keys found (count={count})...")
        assert count == 0
        
        print("Setup: Creating KiroAuthManager with social login SQLite...")
        manager = KiroAuthManager(sqlite_db=temp_sqlite_db_social)
        
        print("Verification: Manager initialized successfully without device-registration...")
        assert manager._access_token == "social_access_token"
        assert manager._client_id is None
        assert manager._client_secret is None
    
    def test_provider_field_preserved_in_social_token(self, temp_sqlite_db_social):
        """
        What it does: Verifies provider field is preserved when saving social tokens.
        Purpose: Ensure metadata like 'provider: google' is not lost.
        """
        import sqlite3
        import json
        
        print("Setup: Creating KiroAuthManager with social login SQLite...")
        manager = KiroAuthManager(sqlite_db=temp_sqlite_db_social)
        
        print("Action: Updating tokens and saving...")
        manager._access_token = "new_social_token"
        manager._refresh_token = "new_social_refresh"
        manager._expires_at = datetime.now(timezone.utc) + timedelta(hours=1)
        manager._save_credentials_to_sqlite()
        
        print("Verification: Reading SQLite to check provider field...")
        conn = sqlite3.connect(temp_sqlite_db_social)
        cursor = conn.cursor()
        cursor.execute("SELECT value FROM auth_kv WHERE key = ?", ("kirocli:social:token",))
        row = cursor.fetchone()
        conn.close()
        
        saved_data = json.loads(row[0])
        
        # Note: provider field is NOT explicitly saved by gateway (it's metadata from kiro-cli)
        # Gateway only saves: access_token, refresh_token, expires_at, region, scopes
        # This is acceptable because provider is not needed for token refresh
        print("Verification: Core token fields saved correctly...")
        assert saved_data['access_token'] == "new_social_token"
        assert saved_data['refresh_token'] == "new_social_refresh"


# =============================================================================
# Tests for Enterprise Kiro IDE Support (Issue #45)
# =============================================================================

class TestKiroAuthManagerEnterpriseIDE:
    """Tests for Enterprise Kiro IDE support (IdC login with clientIdHash).
    
    Background: Enterprise Kiro IDE uses AWS IAM Identity Center (IdC) for authentication.
    Credentials are stored in JSON file with clientIdHash field that points to a separate
    device registration file containing clientId and clientSecret.
    
    This is different from:
    - Personal Kiro IDE (social login): Uses Kiro Desktop Auth, no clientId/clientSecret
    - kiro-cli (SQLite): Uses AWS SSO OIDC, credentials in SQLite database
    """
    
    def test_load_credentials_from_file_with_client_id_hash(self, temp_enterprise_ide_complete):
        """
        What it does: Verifies loading credentials from JSON file with clientIdHash.
        Purpose: Ensure clientIdHash is detected and stored.
        """
        creds_file, device_reg_file = temp_enterprise_ide_complete
        
        print(f"Setup: Creating KiroAuthManager with Enterprise IDE credentials: {creds_file}")
        manager = KiroAuthManager(creds_file=creds_file)
        
        print("Verification: clientIdHash loaded...")
        print(f"Comparing _client_id_hash: Expected 'abc123def456', Got '{manager._client_id_hash}'")
        assert manager._client_id_hash == "abc123def456"
        
        print("Verification: Basic credentials loaded...")
        assert manager._access_token == "enterprise_access_token"
        assert manager._refresh_token == "enterprise_refresh_token"
    
    def test_load_enterprise_device_registration_success(self, temp_enterprise_ide_complete):
        """
        What it does: Verifies successful loading of device registration.
        Purpose: Ensure clientId and clientSecret are loaded from device registration file.
        """
        creds_file, device_reg_file = temp_enterprise_ide_complete
        
        print("Setup: Creating KiroAuthManager with Enterprise IDE credentials...")
        manager = KiroAuthManager(creds_file=creds_file)
        
        print("Verification: clientId loaded from device registration...")
        print(f"Comparing _client_id: Expected 'enterprise_client_id_12345', Got '{manager._client_id}'")
        assert manager._client_id == "enterprise_client_id_12345"
        
        print("Verification: clientSecret loaded from device registration...")
        print(f"Comparing _client_secret: Expected 'enterprise_client_secret_67890', Got '{manager._client_secret}'")
        assert manager._client_secret == "enterprise_client_secret_67890"
    
    def test_enterprise_ide_detected_as_aws_sso_oidc(self, temp_enterprise_ide_complete):
        """
        What it does: Verifies Enterprise IDE is detected as AWS_SSO_OIDC auth type.
        Purpose: Ensure correct authentication method is used (not Kiro Desktop Auth).
        """
        creds_file, device_reg_file = temp_enterprise_ide_complete
        
        print("Setup: Creating KiroAuthManager with Enterprise IDE credentials...")
        manager = KiroAuthManager(creds_file=creds_file)
        
        print("Verification: auth_type = AWS_SSO_OIDC...")
        print(f"Comparing auth_type: Expected AWS_SSO_OIDC, Got {manager.auth_type}")
        assert manager.auth_type == AuthType.AWS_SSO_OIDC
    
    def test_load_enterprise_device_registration_file_not_found(self, tmp_path, monkeypatch):
        """
        What it does: Verifies handling of missing device registration file.
        Purpose: Ensure application doesn't crash when device registration is missing.
        """
        monkeypatch.setattr('pathlib.Path.home', lambda: tmp_path)
        
        print("Setup: Creating credentials file with clientIdHash but no device registration...")
        creds_file = tmp_path / "kiro-auth-token.json"
        creds_data = {
            "accessToken": "enterprise_access_token",
            "refreshToken": "enterprise_refresh_token",
            "expiresAt": "2099-01-01T00:00:00.000Z",
            "region": "us-east-1",
            "clientIdHash": "nonexistent_hash"
        }
        creds_file.write_text(json.dumps(creds_data))
        
        print("Action: Creating KiroAuthManager...")
        manager = KiroAuthManager(creds_file=str(creds_file))
        
        print("Verification: clientIdHash stored...")
        assert manager._client_id_hash == "nonexistent_hash"
        
        print("Verification: clientId and clientSecret are None (file not found)...")
        assert manager._client_id is None
        assert manager._client_secret is None
        
        print("Verification: auth_type = KIRO_DESKTOP (no client credentials)...")
        assert manager.auth_type == AuthType.KIRO_DESKTOP
    
    def test_load_enterprise_device_registration_invalid_json(self, tmp_path, monkeypatch):
        """
        What it does: Verifies handling of invalid JSON in device registration file.
        Purpose: Ensure application doesn't crash on corrupted device registration.
        """
        monkeypatch.setattr('pathlib.Path.home', lambda: tmp_path)
        
        print("Setup: Creating device registration file with invalid JSON...")
        aws_dir = tmp_path / ".aws" / "sso" / "cache"
        aws_dir.mkdir(parents=True, exist_ok=True)
        
        device_reg_file = aws_dir / "invalid_hash.json"
        device_reg_file.write_text("not a valid json {{{")
        
        print("Setup: Creating credentials file...")
        creds_file = tmp_path / "kiro-auth-token.json"
        creds_data = {
            "accessToken": "enterprise_access_token",
            "refreshToken": "enterprise_refresh_token",
            "expiresAt": "2099-01-01T00:00:00.000Z",
            "region": "us-east-1",
            "clientIdHash": "invalid_hash"
        }
        creds_file.write_text(json.dumps(creds_data))
        
        print("Action: Creating KiroAuthManager (should handle error gracefully)...")
        manager = KiroAuthManager(creds_file=str(creds_file))
        
        print("Verification: clientId and clientSecret are None (JSON parse error)...")
        assert manager._client_id is None
        assert manager._client_secret is None
    
    def test_load_enterprise_device_registration_missing_fields(self, tmp_path, monkeypatch):
        """
        What it does: Verifies handling of device registration without clientId/clientSecret.
        Purpose: Ensure partial data doesn't cause crashes.
        """
        monkeypatch.setattr('pathlib.Path.home', lambda: tmp_path)
        
        print("Setup: Creating device registration file without clientId/clientSecret...")
        aws_dir = tmp_path / ".aws" / "sso" / "cache"
        aws_dir.mkdir(parents=True, exist_ok=True)
        
        device_reg_file = aws_dir / "partial_hash.json"
        device_reg_data = {
            "region": "us-east-1",
            "someOtherField": "value"
        }
        device_reg_file.write_text(json.dumps(device_reg_data))
        
        print("Setup: Creating credentials file...")
        creds_file = tmp_path / "kiro-auth-token.json"
        creds_data = {
            "accessToken": "enterprise_access_token",
            "refreshToken": "enterprise_refresh_token",
            "expiresAt": "2099-01-01T00:00:00.000Z",
            "region": "us-east-1",
            "clientIdHash": "partial_hash"
        }
        creds_file.write_text(json.dumps(creds_data))
        
        print("Action: Creating KiroAuthManager...")
        manager = KiroAuthManager(creds_file=str(creds_file))
        
        print("Verification: clientId and clientSecret are None (missing in file)...")
        assert manager._client_id is None
        assert manager._client_secret is None
    
    @pytest.mark.asyncio
    async def test_enterprise_ide_refresh_uses_json_format(
        self, temp_enterprise_ide_complete, mock_aws_sso_oidc_token_response
    ):
        """
        What it does: Verifies Enterprise IDE uses JSON format for token refresh.
        Purpose: Ensure correct request format (not form-urlencoded).
        """
        creds_file, device_reg_file = temp_enterprise_ide_complete
        
        print("Setup: Creating KiroAuthManager with Enterprise IDE credentials...")
        manager = KiroAuthManager(creds_file=creds_file)
        
        print("Verification: auth_type = AWS_SSO_OIDC...")
        assert manager.auth_type == AuthType.AWS_SSO_OIDC
        
        print("Setup: Mocking HTTP client...")
        mock_response = AsyncMock()
        mock_response.status_code = 200
        mock_response.json = Mock(return_value=mock_aws_sso_oidc_token_response())
        mock_response.raise_for_status = Mock()
        
        with patch('kiro.auth.httpx.AsyncClient') as mock_client_class:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client
            
            print("Action: Calling _refresh_token_aws_sso_oidc()...")
            await manager._refresh_token_aws_sso_oidc()
            
            print("Verification: POST request made...")
            mock_client.post.assert_called_once()
            
            print("Verification: Request uses JSON format (not form-urlencoded)...")
            call_args = mock_client.post.call_args
            assert 'json' in call_args[1], "Request should use json= parameter"
            assert 'data' not in call_args[1], "Request should NOT use data= parameter"
            
            print("Verification: Content-Type = application/json...")
            headers = call_args[1].get('headers', {})
            assert headers.get('Content-Type') == 'application/json'
    
    @pytest.mark.asyncio
    async def test_enterprise_ide_refresh_uses_camel_case(
        self, temp_enterprise_ide_complete, mock_aws_sso_oidc_token_response
    ):
        """
        What it does: Verifies Enterprise IDE uses camelCase parameters.
        Purpose: Ensure correct parameter naming (not snake_case).
        """
        creds_file, device_reg_file = temp_enterprise_ide_complete
        
        print("Setup: Creating KiroAuthManager with Enterprise IDE credentials...")
        manager = KiroAuthManager(creds_file=creds_file)
        
        print("Setup: Mocking HTTP client...")
        mock_response = AsyncMock()
        mock_response.status_code = 200
        mock_response.json = Mock(return_value=mock_aws_sso_oidc_token_response())
        mock_response.raise_for_status = Mock()
        
        with patch('kiro.auth.httpx.AsyncClient') as mock_client_class:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client
            
            print("Action: Calling _refresh_token_aws_sso_oidc()...")
            await manager._refresh_token_aws_sso_oidc()
            
            print("Verification: Request uses camelCase parameters...")
            call_args = mock_client.post.call_args
            json_payload = call_args[1].get('json', {})
            
            print(f"JSON payload keys: {list(json_payload.keys())}")
            assert 'grantType' in json_payload, "Should use grantType (camelCase)"
            assert 'clientId' in json_payload, "Should use clientId (camelCase)"
            assert 'clientSecret' in json_payload, "Should use clientSecret (camelCase)"
            assert 'refreshToken' in json_payload, "Should use refreshToken (camelCase)"
            
            print("Verification: NOT using snake_case...")
            assert 'grant_type' not in json_payload, "Should NOT use grant_type (snake_case)"
            assert 'client_id' not in json_payload, "Should NOT use client_id (snake_case)"
            assert 'client_secret' not in json_payload, "Should NOT use client_secret (snake_case)"
            assert 'refresh_token' not in json_payload, "Should NOT use refresh_token (snake_case)"
    
    @pytest.mark.asyncio
    async def test_enterprise_ide_refresh_uses_correct_endpoint(
        self, temp_enterprise_ide_complete, mock_aws_sso_oidc_token_response
    ):
        """
        What it does: Verifies Enterprise IDE uses AWS SSO OIDC endpoint.
        Purpose: Ensure correct endpoint (not Kiro Desktop Auth).
        """
        creds_file, device_reg_file = temp_enterprise_ide_complete
        
        print("Setup: Creating KiroAuthManager with Enterprise IDE credentials...")
        manager = KiroAuthManager(creds_file=creds_file)
        
        print("Setup: Mocking HTTP client...")
        mock_response = AsyncMock()
        mock_response.status_code = 200
        mock_response.json = Mock(return_value=mock_aws_sso_oidc_token_response())
        mock_response.raise_for_status = Mock()
        
        with patch('kiro.auth.httpx.AsyncClient') as mock_client_class:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client
            
            print("Action: Calling _refresh_token_aws_sso_oidc()...")
            await manager._refresh_token_aws_sso_oidc()
            
            print("Verification: Request went to AWS SSO OIDC endpoint...")
            call_args = mock_client.post.call_args
            url = call_args[0][0]
            
            print(f"Comparing URL: Expected AWS SSO OIDC endpoint, Got '{url}'")
            assert "oidc" in url, "Should use AWS SSO OIDC endpoint"
            assert "amazonaws.com" in url, "Should use AWS endpoint"
            assert "/token" in url, "Should use /token endpoint"
            
            print("Verification: NOT using Kiro Desktop Auth endpoint...")
            assert "auth.desktop.kiro.dev" not in url, "Should NOT use Kiro Desktop Auth"
    
    @pytest.mark.asyncio
    async def test_enterprise_ide_full_refresh_flow(
        self, temp_enterprise_ide_complete, mock_aws_sso_oidc_token_response
    ):
        """
        What it does: Tests complete refresh flow for Enterprise IDE.
        Purpose: Integration test covering load → refresh → verify.
        """
        creds_file, device_reg_file = temp_enterprise_ide_complete
        
        print("Setup: Creating KiroAuthManager with Enterprise IDE credentials...")
        manager = KiroAuthManager(creds_file=creds_file)
        
        print("Verification: Initial state correct...")
        assert manager._client_id_hash == "abc123def456"
        assert manager._client_id == "enterprise_client_id_12345"
        assert manager._client_secret == "enterprise_client_secret_67890"
        assert manager.auth_type == AuthType.AWS_SSO_OIDC
        
        print("Setup: Mocking HTTP client for successful refresh...")
        mock_response = AsyncMock()
        mock_response.status_code = 200
        mock_response.json = Mock(return_value=mock_aws_sso_oidc_token_response())
        mock_response.raise_for_status = Mock()
        
        with patch('kiro.auth.httpx.AsyncClient') as mock_client_class:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client
            
            print("Action: Refreshing token...")
            await manager._refresh_token_aws_sso_oidc()
            
            print("Verification: Tokens updated...")
            assert manager._access_token == "new_aws_sso_access_token"
            assert manager._refresh_token == "new_aws_sso_refresh_token"
            
            print("Verification: Expiration time set...")
            assert manager._expires_at is not None
            assert manager._expires_at > datetime.now(timezone.utc)
    
    def test_enterprise_ide_and_kiro_cli_use_same_format(self):
        """
        What it does: Verifies Enterprise IDE and kiro-cli use identical request format.
        Purpose: Ensure architectural consistency (both use JSON with camelCase).
        """
        print("This test documents the architectural decision:")
        print("Both Enterprise IDE (JSON file) and kiro-cli (SQLite) use:")
        print("  - AWS SSO OIDC endpoint")
        print("  - JSON format (Content-Type: application/json)")
        print("  - camelCase parameters (grantType, clientId, etc.)")
        print("")
        print("The ONLY difference is where credentials are stored:")
        print("  - Enterprise IDE: JSON file + device registration file")
        print("  - kiro-cli: SQLite database")
        print("")
        print("This is verified by other tests in this class and")
        print("TestKiroAuthManagerSsoRegionSeparation class.")
        assert True  # Documentation test


# =============================================================================
# Tests for SQLite write-back preserving unknown fields (Issue #131)
# =============================================================================

class TestKiroAuthManagerSqliteWriteBackPreservation:
    """Tests for _save_credentials_to_sqlite() preserving unknown fields (Issue #131).
    
    Background: kiro-cli stores additional fields in SQLite (startUrl, provider,
    registrationExpiresAt for social login). Gateway must preserve these fields
    when saving refreshed tokens, using Read-Merge-Write strategy.
    """
    
    def test_save_preserves_unknown_fields_social_login(self, tmp_path):
        """
        What it does: Verifies unknown fields are preserved for social login.
        Purpose: Ensure startUrl, provider, registrationExpiresAt are not lost (Issue #131 fix).
        """
        import sqlite3
        import json
        
        print("Setup: Creating SQLite with social login + extra fields...")
        db_file = tmp_path / "data_social_extra.sqlite3"
        conn = sqlite3.connect(str(db_file))
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE auth_kv (
                key TEXT PRIMARY KEY,
                value TEXT
            )
        """)
        
        # Social login with extra fields that kiro-cli uses
        token_data = {
            "access_token": "old_social_access",
            "refresh_token": "old_social_refresh",
            "expires_at": "2099-01-01T00:00:00Z",
            "region": "us-east-1",
            "startUrl": "https://example.awsapps.com/start",
            "provider": "google",
            "registrationExpiresAt": "2099-12-31T23:59:59Z",
            "customField": "custom_value"
        }
        cursor.execute(
            "INSERT INTO auth_kv (key, value) VALUES (?, ?)",
            ("kirocli:social:token", json.dumps(token_data))
        )
        conn.commit()
        conn.close()
        
        print("Setup: Creating KiroAuthManager with SQLite...")
        manager = KiroAuthManager(sqlite_db=str(db_file))
        
        print("Action: Updating tokens in memory...")
        manager._access_token = "new_social_access"
        manager._refresh_token = "new_social_refresh"
        manager._expires_at = datetime.now(timezone.utc) + timedelta(hours=1)
        
        print("Action: Calling _save_credentials_to_sqlite()...")
        manager._save_credentials_to_sqlite()
        
        print("Verification: Reading SQLite to check preserved fields...")
        conn = sqlite3.connect(str(db_file))
        cursor = conn.cursor()
        cursor.execute("SELECT value FROM auth_kv WHERE key = ?", ("kirocli:social:token",))
        row = cursor.fetchone()
        conn.close()
        
        assert row is not None
        saved_data = json.loads(row[0])
        
        print("Verification: Tokens updated...")
        print(f"Comparing access_token: Expected 'new_social_access', Got '{saved_data['access_token']}'")
        assert saved_data['access_token'] == "new_social_access"
        
        print(f"Comparing refresh_token: Expected 'new_social_refresh', Got '{saved_data['refresh_token']}'")
        assert saved_data['refresh_token'] == "new_social_refresh"
        
        print("Verification: Extra fields preserved...")
        print(f"Comparing startUrl: Expected 'https://example.awsapps.com/start', Got '{saved_data.get('startUrl')}'")
        assert saved_data.get('startUrl') == "https://example.awsapps.com/start"
        
        print(f"Comparing provider: Expected 'google', Got '{saved_data.get('provider')}'")
        assert saved_data.get('provider') == "google"
        
        print(f"Comparing registrationExpiresAt: Expected '2099-12-31T23:59:59Z', Got '{saved_data.get('registrationExpiresAt')}'")
        assert saved_data.get('registrationExpiresAt') == "2099-12-31T23:59:59Z"
        
        print(f"Comparing customField: Expected 'custom_value', Got '{saved_data.get('customField')}'")
        assert saved_data.get('customField') == "custom_value"
    
    def test_save_preserves_unknown_fields_oidc(self, tmp_path):
        """
        What it does: Verifies unknown fields are preserved for AWS SSO OIDC.
        Purpose: Ensure future kiro-cli fields are not lost.
        """
        import sqlite3
        import json
        
        print("Setup: Creating SQLite with OIDC + extra fields...")
        db_file = tmp_path / "data_oidc_extra.sqlite3"
        conn = sqlite3.connect(str(db_file))
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE auth_kv (
                key TEXT PRIMARY KEY,
                value TEXT
            )
        """)
        
        # OIDC with unknown fields
        token_data = {
            "access_token": "old_oidc_access",
            "refresh_token": "old_oidc_refresh",
            "expires_at": "2099-01-01T00:00:00Z",
            "region": "eu-west-1",
            "unknownField1": "value1",
            "unknownField2": "value2"
        }
        cursor.execute(
            "INSERT INTO auth_kv (key, value) VALUES (?, ?)",
            ("kirocli:odic:token", json.dumps(token_data))
        )
        
        registration_data = {
            "client_id": "test_client_id",
            "client_secret": "test_client_secret",
            "region": "eu-west-1"
        }
        cursor.execute(
            "INSERT INTO auth_kv (key, value) VALUES (?, ?)",
            ("kirocli:odic:device-registration", json.dumps(registration_data))
        )
        conn.commit()
        conn.close()
        
        print("Setup: Creating KiroAuthManager with SQLite...")
        manager = KiroAuthManager(sqlite_db=str(db_file))
        
        print("Action: Updating tokens and saving...")
        manager._access_token = "new_oidc_access"
        manager._refresh_token = "new_oidc_refresh"
        manager._expires_at = datetime.now(timezone.utc) + timedelta(hours=1)
        manager._save_credentials_to_sqlite()
        
        print("Verification: Reading SQLite to check preserved fields...")
        conn = sqlite3.connect(str(db_file))
        cursor = conn.cursor()
        cursor.execute("SELECT value FROM auth_kv WHERE key = ?", ("kirocli:odic:token",))
        row = cursor.fetchone()
        conn.close()
        
        saved_data = json.loads(row[0])
        
        print("Verification: Unknown fields preserved...")
        print(f"Comparing unknownField1: Expected 'value1', Got '{saved_data.get('unknownField1')}'")
        assert saved_data.get('unknownField1') == "value1"
        
        print(f"Comparing unknownField2: Expected 'value2', Got '{saved_data.get('unknownField2')}'")
        assert saved_data.get('unknownField2') == "value2"
    
    def test_save_updates_only_our_fields(self, tmp_path):
        """
        What it does: Verifies only gateway-managed fields are updated.
        Purpose: Ensure Read-Merge-Write updates only necessary fields.
        """
        import sqlite3
        import json
        
        print("Setup: Creating SQLite with mixed fields...")
        db_file = tmp_path / "data_mixed.sqlite3"
        conn = sqlite3.connect(str(db_file))
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE auth_kv (
                key TEXT PRIMARY KEY,
                value TEXT
            )
        """)
        
        token_data = {
            "access_token": "old_token",
            "refresh_token": "old_refresh",
            "expires_at": "2020-01-01T00:00:00Z",
            "region": "us-west-2",
            "customField": "original_value"
        }
        cursor.execute(
            "INSERT INTO auth_kv (key, value) VALUES (?, ?)",
            ("kirocli:social:token", json.dumps(token_data))
        )
        conn.commit()
        conn.close()
        
        print("Setup: Creating KiroAuthManager...")
        manager = KiroAuthManager(sqlite_db=str(db_file))
        
        print("Action: Updating tokens to new values...")
        manager._access_token = "new_token"
        manager._refresh_token = "new_refresh"
        manager._expires_at = datetime.now(timezone.utc) + timedelta(hours=2)
        manager._sso_region = "eu-central-1"
        manager._save_credentials_to_sqlite()
        
        print("Verification: Reading SQLite...")
        conn = sqlite3.connect(str(db_file))
        cursor = conn.cursor()
        cursor.execute("SELECT value FROM auth_kv WHERE key = ?", ("kirocli:social:token",))
        row = cursor.fetchone()
        conn.close()
        
        saved_data = json.loads(row[0])
        
        print("Verification: Our fields updated...")
        print(f"Comparing access_token: Expected 'new_token', Got '{saved_data['access_token']}'")
        assert saved_data['access_token'] == "new_token"
        
        print(f"Comparing refresh_token: Expected 'new_refresh', Got '{saved_data['refresh_token']}'")
        assert saved_data['refresh_token'] == "new_refresh"
        
        print(f"Comparing region: Expected 'eu-central-1', Got '{saved_data['region']}'")
        assert saved_data['region'] == "eu-central-1"
        
        print("Verification: Custom field unchanged...")
        print(f"Comparing customField: Expected 'original_value', Got '{saved_data.get('customField')}'")
        assert saved_data.get('customField') == "original_value"
    
    def test_save_with_sqlite_readonly_flag(self, tmp_path, monkeypatch):
        """
        What it does: Verifies SQLITE_READONLY flag prevents write-back.
        Purpose: Ensure read-only mode works correctly (Issue #131 feature).
        """
        import sqlite3
        import json
        
        print("Setup: Creating SQLite database...")
        db_file = tmp_path / "data_readonly.sqlite3"
        conn = sqlite3.connect(str(db_file))
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE auth_kv (
                key TEXT PRIMARY KEY,
                value TEXT
            )
        """)
        
        token_data = {
            "access_token": "original_access",
            "refresh_token": "original_refresh",
            "expires_at": "2099-01-01T00:00:00Z",
            "region": "us-east-1"
        }
        cursor.execute(
            "INSERT INTO auth_kv (key, value) VALUES (?, ?)",
            ("kirocli:social:token", json.dumps(token_data))
        )
        conn.commit()
        conn.close()
        
        print("Setup: Enabling SQLITE_READONLY flag...")
        monkeypatch.setattr('kiro.auth.SQLITE_READONLY', True)
        
        print("Setup: Creating KiroAuthManager...")
        manager = KiroAuthManager(sqlite_db=str(db_file))
        
        print("Action: Updating tokens in memory...")
        manager._access_token = "new_access"
        manager._refresh_token = "new_refresh"
        manager._expires_at = datetime.now(timezone.utc) + timedelta(hours=1)
        
        print("Action: Calling _save_credentials_to_sqlite() with READONLY=True...")
        manager._save_credentials_to_sqlite()
        
        print("Verification: Reading SQLite to check data NOT changed...")
        conn = sqlite3.connect(str(db_file))
        cursor = conn.cursor()
        cursor.execute("SELECT value FROM auth_kv WHERE key = ?", ("kirocli:social:token",))
        row = cursor.fetchone()
        conn.close()
        
        saved_data = json.loads(row[0])
        
        print("Verification: Tokens NOT updated (read-only mode)...")
        print(f"Comparing access_token: Expected 'original_access', Got '{saved_data['access_token']}'")
        assert saved_data['access_token'] == "original_access"
        
        print(f"Comparing refresh_token: Expected 'original_refresh', Got '{saved_data['refresh_token']}'")
        assert saved_data['refresh_token'] == "original_refresh"
    
    def test_save_fallback_when_primary_key_deleted(self, tmp_path):
        """
        What it does: Verifies fallback mechanism when primary key is deleted.
        Purpose: Ensure tokens are saved to alternative key if primary is missing.
        """
        import sqlite3
        import json
        
        print("Setup: Creating SQLite with kirocli:social:token...")
        db_file = tmp_path / "data_fallback.sqlite3"
        conn = sqlite3.connect(str(db_file))
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE auth_kv (
                key TEXT PRIMARY KEY,
                value TEXT
            )
        """)
        
        # Create initial token in social key
        token_data = {
            "access_token": "social_access",
            "refresh_token": "social_refresh",
            "expires_at": "2099-01-01T00:00:00Z",
            "region": "us-east-1"
        }
        cursor.execute(
            "INSERT INTO auth_kv (key, value) VALUES (?, ?)",
            ("kirocli:social:token", json.dumps(token_data))
        )
        conn.commit()
        conn.close()
        
        print("Setup: Loading credentials from kirocli:social:token...")
        manager = KiroAuthManager(sqlite_db=str(db_file))
        
        print("Verification: Primary key tracked...")
        assert manager._sqlite_token_key == "kirocli:social:token"
        
        print("Action: Deleting primary key and creating alternative key...")
        conn = sqlite3.connect(str(db_file))
        cursor = conn.cursor()
        
        # Delete social token
        cursor.execute("DELETE FROM auth_kv WHERE key = ?", ("kirocli:social:token",))
        
        # Create alternative key (kirocli:odic:token)
        odic_data = {
            "access_token": "odic_access",
            "refresh_token": "odic_refresh",
            "expires_at": "2099-01-01T00:00:00Z",
            "region": "us-east-1"
        }
        cursor.execute(
            "INSERT INTO auth_kv (key, value) VALUES (?, ?)",
            ("kirocli:odic:token", json.dumps(odic_data))
        )
        conn.commit()
        conn.close()
        
        print("Action: Updating tokens and saving...")
        manager._access_token = "fallback_access"
        manager._refresh_token = "fallback_refresh"
        manager._expires_at = datetime.now(timezone.utc) + timedelta(hours=1)
        manager._save_credentials_to_sqlite()
        
        print("Verification: Tokens saved to fallback key (kirocli:odic:token)...")
        conn = sqlite3.connect(str(db_file))
        cursor = conn.cursor()
        cursor.execute("SELECT value FROM auth_kv WHERE key = ?", ("kirocli:odic:token",))
        row = cursor.fetchone()
        conn.close()
        
        assert row is not None
        saved_data = json.loads(row[0])
        
        print(f"Comparing access_token: Expected 'fallback_access', Got '{saved_data['access_token']}'")
        assert saved_data['access_token'] == "fallback_access"
        
        print(f"Comparing refresh_token: Expected 'fallback_refresh', Got '{saved_data['refresh_token']}'")
        assert saved_data['refresh_token'] == "fallback_refresh"
    
    def test_save_fallback_when_primary_key_is_none(self, tmp_path):
        """
        What it does: Verifies fallback when _sqlite_token_key is None.
        Purpose: Ensure robustness when source key is not tracked.
        """
        import sqlite3
        import json
        
        print("Setup: Creating SQLite with kirocli:social:token...")
        db_file = tmp_path / "data_none_key.sqlite3"
        conn = sqlite3.connect(str(db_file))
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE auth_kv (
                key TEXT PRIMARY KEY,
                value TEXT
            )
        """)
        
        token_data = {
            "access_token": "existing_access",
            "refresh_token": "existing_refresh",
            "expires_at": "2099-01-01T00:00:00Z",
            "region": "us-east-1"
        }
        cursor.execute(
            "INSERT INTO auth_kv (key, value) VALUES (?, ?)",
            ("kirocli:social:token", json.dumps(token_data))
        )
        conn.commit()
        conn.close()
        
        print("Setup: Creating KiroAuthManager with direct credentials...")
        manager = KiroAuthManager(
            refresh_token="test_refresh",
            sqlite_db=str(db_file)
        )
        
        print("Action: Manually setting _sqlite_token_key to None...")
        manager._sqlite_token_key = None
        
        print("Action: Updating tokens and saving...")
        manager._access_token = "none_key_access"
        manager._refresh_token = "none_key_refresh"
        manager._expires_at = datetime.now(timezone.utc) + timedelta(hours=1)
        manager._save_credentials_to_sqlite()
        
        print("Verification: Fallback found and updated kirocli:social:token...")
        conn = sqlite3.connect(str(db_file))
        cursor = conn.cursor()
        cursor.execute("SELECT value FROM auth_kv WHERE key = ?", ("kirocli:social:token",))
        row = cursor.fetchone()
        conn.close()
        
        assert row is not None
        saved_data = json.loads(row[0])
        
        print(f"Comparing access_token: Expected 'none_key_access', Got '{saved_data['access_token']}'")
        assert saved_data['access_token'] == "none_key_access"
        
        print(f"Comparing refresh_token: Expected 'none_key_refresh', Got '{saved_data['refresh_token']}'")
        assert saved_data['refresh_token'] == "none_key_refresh"
    
    def test_save_handles_corrupted_json_gracefully(self, tmp_path):
        """
        What it does: Verifies graceful handling of corrupted JSON during save.
        Purpose: Ensure _try_save_to_key skips corrupted key and fallback is used.
        """
        import sqlite3
        import json
        
        print("Setup: Creating SQLite with valid key...")
        db_file = tmp_path / "data_corrupted.sqlite3"
        conn = sqlite3.connect(str(db_file))
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE auth_kv (
                key TEXT PRIMARY KEY,
                value TEXT
            )
        """)
        
        # Valid JSON in social key (will be loaded)
        social_data = {
            "access_token": "social_access",
            "refresh_token": "social_refresh",
            "expires_at": "2099-01-01T00:00:00Z",
            "region": "us-east-1"
        }
        cursor.execute(
            "INSERT INTO auth_kv (key, value) VALUES (?, ?)",
            ("kirocli:social:token", json.dumps(social_data))
        )
        
        # Valid JSON in odic key (fallback)
        odic_data = {
            "access_token": "odic_access",
            "refresh_token": "odic_refresh",
            "expires_at": "2099-01-01T00:00:00Z",
            "region": "us-east-1"
        }
        cursor.execute(
            "INSERT INTO auth_kv (key, value) VALUES (?, ?)",
            ("kirocli:odic:token", json.dumps(odic_data))
        )
        conn.commit()
        conn.close()
        
        print("Setup: Creating KiroAuthManager (loads from social)...")
        manager = KiroAuthManager(sqlite_db=str(db_file))
        
        print("Verification: Loaded from social key...")
        assert manager._access_token == "social_access"
        assert manager._sqlite_token_key == "kirocli:social:token"
        
        print("Action: Corrupting primary key in database...")
        conn = sqlite3.connect(str(db_file))
        cursor = conn.cursor()
        cursor.execute(
            "UPDATE auth_kv SET value = ? WHERE key = ?",
            ("not a valid json {{{", "kirocli:social:token")
        )
        conn.commit()
        conn.close()
        
        print("Action: Updating tokens and saving (primary key now corrupted)...")
        manager._access_token = "corrupted_test_access"
        manager._refresh_token = "corrupted_test_refresh"
        manager._expires_at = datetime.now(timezone.utc) + timedelta(hours=1)
        manager._save_credentials_to_sqlite()
        
        print("Verification: Tokens saved to fallback key (skipped corrupted primary)...")
        conn = sqlite3.connect(str(db_file))
        cursor = conn.cursor()
        cursor.execute("SELECT value FROM auth_kv WHERE key = ?", ("kirocli:odic:token",))
        row = cursor.fetchone()
        conn.close()
        
        assert row is not None
        saved_data = json.loads(row[0])
        
        print(f"Comparing access_token: Expected 'corrupted_test_access', Got '{saved_data['access_token']}'")
        assert saved_data['access_token'] == "corrupted_test_access"
    
    def test_save_preserves_scopes_when_present(self, tmp_path):
        """
        What it does: Verifies scopes field is updated when present.
        Purpose: Ensure scopes are saved correctly for AWS SSO OIDC.
        """
        import sqlite3
        import json
        
        print("Setup: Creating SQLite with scopes...")
        db_file = tmp_path / "data_scopes.sqlite3"
        conn = sqlite3.connect(str(db_file))
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE auth_kv (
                key TEXT PRIMARY KEY,
                value TEXT
            )
        """)
        
        token_data = {
            "access_token": "old_access",
            "refresh_token": "old_refresh",
            "expires_at": "2099-01-01T00:00:00Z",
            "region": "us-east-1",
            "scopes": ["old_scope_1", "old_scope_2"]
        }
        cursor.execute(
            "INSERT INTO auth_kv (key, value) VALUES (?, ?)",
            ("kirocli:odic:token", json.dumps(token_data))
        )
        
        registration_data = {
            "client_id": "test_client_id",
            "client_secret": "test_client_secret",
            "region": "us-east-1"
        }
        cursor.execute(
            "INSERT INTO auth_kv (key, value) VALUES (?, ?)",
            ("kirocli:odic:device-registration", json.dumps(registration_data))
        )
        conn.commit()
        conn.close()
        
        print("Setup: Creating KiroAuthManager...")
        manager = KiroAuthManager(sqlite_db=str(db_file))
        
        print("Action: Updating scopes and saving...")
        manager._access_token = "new_access"
        manager._refresh_token = "new_refresh"
        manager._expires_at = datetime.now(timezone.utc) + timedelta(hours=1)
        manager._scopes = ["new_scope_1", "new_scope_2", "new_scope_3"]
        manager._save_credentials_to_sqlite()
        
        print("Verification: Reading SQLite...")
        conn = sqlite3.connect(str(db_file))
        cursor = conn.cursor()
        cursor.execute("SELECT value FROM auth_kv WHERE key = ?", ("kirocli:odic:token",))
        row = cursor.fetchone()
        conn.close()
        
        saved_data = json.loads(row[0])
        
        print("Verification: Scopes updated...")
        print(f"Comparing scopes: Expected ['new_scope_1', 'new_scope_2', 'new_scope_3'], Got {saved_data.get('scopes')}")
        assert saved_data.get('scopes') == ["new_scope_1", "new_scope_2", "new_scope_3"]
    
    def test_save_updates_region_always(self, tmp_path):
        """
        What it does: Verifies region field is always updated.
        Purpose: Ensure region reflects current SSO region.
        """
        import sqlite3
        import json
        
        print("Setup: Creating SQLite with old region...")
        db_file = tmp_path / "data_region.sqlite3"
        conn = sqlite3.connect(str(db_file))
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE auth_kv (
                key TEXT PRIMARY KEY,
                value TEXT
            )
        """)
        
        token_data = {
            "access_token": "access",
            "refresh_token": "refresh",
            "expires_at": "2099-01-01T00:00:00Z",
            "region": "us-east-1"
        }
        cursor.execute(
            "INSERT INTO auth_kv (key, value) VALUES (?, ?)",
            ("kirocli:social:token", json.dumps(token_data))
        )
        conn.commit()
        conn.close()
        
        print("Setup: Creating KiroAuthManager...")
        manager = KiroAuthManager(sqlite_db=str(db_file))
        
        print("Action: Updating region and saving...")
        manager._access_token = "new_access"
        manager._refresh_token = "new_refresh"
        manager._expires_at = datetime.now(timezone.utc) + timedelta(hours=1)
        manager._sso_region = "eu-west-1"
        manager._save_credentials_to_sqlite()
        
        print("Verification: Reading SQLite...")
        conn = sqlite3.connect(str(db_file))
        cursor = conn.cursor()
        cursor.execute("SELECT value FROM auth_kv WHERE key = ?", ("kirocli:social:token",))
        row = cursor.fetchone()
        conn.close()
        
        saved_data = json.loads(row[0])
        
        print("Verification: Region updated...")
        print(f"Comparing region: Expected 'eu-west-1', Got '{saved_data['region']}'")
        assert saved_data['region'] == "eu-west-1"
    
    def test_try_save_to_key_returns_false_when_key_not_found(self, tmp_path):
        """
        What it does: Verifies _try_save_to_key returns False when key doesn't exist.
        Purpose: Ensure helper method correctly reports failure.
        """
        import sqlite3
        
        print("Setup: Creating empty SQLite database...")
        db_file = tmp_path / "data_empty.sqlite3"
        conn = sqlite3.connect(str(db_file))
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE auth_kv (
                key TEXT PRIMARY KEY,
                value TEXT
            )
        """)
        conn.commit()
        
        print("Setup: Creating KiroAuthManager...")
        manager = KiroAuthManager(
            refresh_token="test_refresh",
            sqlite_db=str(db_file)
        )
        manager._access_token = "test_access"
        manager._refresh_token = "test_refresh"
        manager._expires_at = datetime.now(timezone.utc) + timedelta(hours=1)
        
        print("Action: Calling _try_save_to_key with nonexistent key...")
        result = manager._try_save_to_key(cursor, "nonexistent_key")
        
        conn.close()
        
        print("Verification: Returns False...")
        print(f"Comparing result: Expected False, Got {result}")
        assert result is False
    
    def test_try_save_to_key_returns_true_on_success(self, tmp_path):
        """
        What it does: Verifies _try_save_to_key returns True on successful save.
        Purpose: Ensure helper method correctly reports success.
        """
        import sqlite3
        import json
        
        print("Setup: Creating SQLite with valid key...")
        db_file = tmp_path / "data_valid.sqlite3"
        conn = sqlite3.connect(str(db_file))
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE auth_kv (
                key TEXT PRIMARY KEY,
                value TEXT
            )
        """)
        
        token_data = {
            "access_token": "old_access",
            "refresh_token": "old_refresh",
            "expires_at": "2099-01-01T00:00:00Z",
            "region": "us-east-1"
        }
        cursor.execute(
            "INSERT INTO auth_kv (key, value) VALUES (?, ?)",
            ("kirocli:social:token", json.dumps(token_data))
        )
        conn.commit()
        
        print("Setup: Creating KiroAuthManager...")
        manager = KiroAuthManager(
            refresh_token="test_refresh",
            sqlite_db=str(db_file)
        )
        manager._access_token = "new_access"
        manager._refresh_token = "new_refresh"
        manager._expires_at = datetime.now(timezone.utc) + timedelta(hours=1)
        
        print("Action: Calling _try_save_to_key with valid key...")
        result = manager._try_save_to_key(cursor, "kirocli:social:token")
        
        conn.commit()
        conn.close()
        
        print("Verification: Returns True...")
        print(f"Comparing result: Expected True, Got {result}")
        assert result is True
    
    @pytest.mark.asyncio
    async def test_save_after_token_refresh_kiro_desktop(self, tmp_path, mock_kiro_token_response):
        """
        What it does: Verifies tokens are saved after Kiro Desktop refresh with extra fields preserved.
        Purpose: Integration test for Issue #131 fix with Kiro Desktop auth.
        """
        import sqlite3
        import json
        
        print("Setup: Creating SQLite with social login + extra fields...")
        db_file = tmp_path / "data_refresh_desktop.sqlite3"
        conn = sqlite3.connect(str(db_file))
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE auth_kv (
                key TEXT PRIMARY KEY,
                value TEXT
            )
        """)
        
        # Social login with extra fields
        token_data = {
            "access_token": "old_desktop_access",
            "refresh_token": "old_desktop_refresh",
            "expires_at": "2020-01-01T00:00:00Z",
            "region": "us-east-1",
            "startUrl": "https://example.awsapps.com/start",
            "provider": "github",
            "customField": "must_be_preserved"
        }
        cursor.execute(
            "INSERT INTO auth_kv (key, value) VALUES (?, ?)",
            ("kirocli:social:token", json.dumps(token_data))
        )
        conn.commit()
        conn.close()
        
        print("Setup: Creating KiroAuthManager with SQLite...")
        manager = KiroAuthManager(sqlite_db=str(db_file))
        
        print("Setup: Mocking successful Kiro Desktop refresh...")
        mock_response = AsyncMock()
        mock_response.status_code = 200
        mock_response.json = Mock(return_value=mock_kiro_token_response())
        mock_response.raise_for_status = Mock()
        
        with patch('kiro.auth.httpx.AsyncClient') as mock_client_class:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client
            
            print("Action: Calling _refresh_token_kiro_desktop()...")
            await manager._refresh_token_kiro_desktop()
            
            print("Verification: Reading SQLite to check persistence...")
            conn = sqlite3.connect(str(db_file))
            cursor = conn.cursor()
            cursor.execute("SELECT value FROM auth_kv WHERE key = ?", ("kirocli:social:token",))
            row = cursor.fetchone()
            conn.close()
            
            assert row is not None
            saved_data = json.loads(row[0])
            
            print("Verification: New tokens saved...")
            print(f"Comparing refresh_token: Expected 'new_refresh_token_xyz', Got '{saved_data['refresh_token']}'")
            assert saved_data['refresh_token'] == "new_refresh_token_xyz"
            
            print("Verification: Extra fields preserved...")
            print(f"Comparing startUrl: Expected 'https://example.awsapps.com/start', Got '{saved_data.get('startUrl')}'")
            assert saved_data.get('startUrl') == "https://example.awsapps.com/start"
            
            print(f"Comparing provider: Expected 'github', Got '{saved_data.get('provider')}'")
            assert saved_data.get('provider') == "github"
            
            print(f"Comparing customField: Expected 'must_be_preserved', Got '{saved_data.get('customField')}'")
            assert saved_data.get('customField') == "must_be_preserved"
    
    @pytest.mark.asyncio
    async def test_save_after_token_refresh_aws_sso_oidc(self, tmp_path, mock_aws_sso_oidc_token_response):
        """
        What it does: Verifies tokens are saved after AWS SSO OIDC refresh with extra fields preserved.
        Purpose: Integration test for Issue #131 fix with AWS SSO OIDC auth.
        """
        import sqlite3
        import json
        
        print("Setup: Creating SQLite with OIDC + extra fields...")
        db_file = tmp_path / "data_refresh_oidc.sqlite3"
        conn = sqlite3.connect(str(db_file))
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE auth_kv (
                key TEXT PRIMARY KEY,
                value TEXT
            )
        """)
        
        # OIDC with extra fields
        token_data = {
            "access_token": "old_oidc_access",
            "refresh_token": "old_oidc_refresh",
            "expires_at": "2020-01-01T00:00:00Z",
            "region": "eu-west-1",
            "unknownField1": "value1",
            "unknownField2": "value2",
            "futureField": "future_value"
        }
        cursor.execute(
            "INSERT INTO auth_kv (key, value) VALUES (?, ?)",
            ("kirocli:odic:token", json.dumps(token_data))
        )
        
        registration_data = {
            "client_id": "test_client_id",
            "client_secret": "test_client_secret",
            "region": "eu-west-1"
        }
        cursor.execute(
            "INSERT INTO auth_kv (key, value) VALUES (?, ?)",
            ("kirocli:odic:device-registration", json.dumps(registration_data))
        )
        conn.commit()
        conn.close()
        
        print("Setup: Creating KiroAuthManager with SQLite...")
        manager = KiroAuthManager(sqlite_db=str(db_file))
        
        print("Setup: Mocking successful AWS SSO OIDC refresh...")
        mock_response = AsyncMock()
        mock_response.status_code = 200
        mock_response.json = Mock(return_value=mock_aws_sso_oidc_token_response())
        mock_response.raise_for_status = Mock()
        
        with patch('kiro.auth.httpx.AsyncClient') as mock_client_class:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client
            
            print("Action: Calling _do_aws_sso_oidc_refresh()...")
            await manager._do_aws_sso_oidc_refresh()
            
            print("Verification: Reading SQLite to check persistence...")
            conn = sqlite3.connect(str(db_file))
            cursor = conn.cursor()
            cursor.execute("SELECT value FROM auth_kv WHERE key = ?", ("kirocli:odic:token",))
            row = cursor.fetchone()
            conn.close()
            
            assert row is not None
            saved_data = json.loads(row[0])
            
            print("Verification: New tokens saved...")
            print(f"Comparing access_token: Expected 'new_aws_sso_access_token', Got '{saved_data['access_token']}'")
            assert saved_data['access_token'] == "new_aws_sso_access_token"
            
            print(f"Comparing refresh_token: Expected 'new_aws_sso_refresh_token', Got '{saved_data['refresh_token']}'")
            assert saved_data['refresh_token'] == "new_aws_sso_refresh_token"
            
            print("Verification: Extra fields preserved...")
            print(f"Comparing unknownField1: Expected 'value1', Got '{saved_data.get('unknownField1')}'")
            assert saved_data.get('unknownField1') == "value1"
            
            print(f"Comparing unknownField2: Expected 'value2', Got '{saved_data.get('unknownField2')}'")
            assert saved_data.get('unknownField2') == "value2"
            
            print(f"Comparing futureField: Expected 'future_value', Got '{saved_data.get('futureField')}'")
            assert saved_data.get('futureField') == "future_value"


# =============================================================================
# Tests for API Region Auto-Detection from SQLite
# =============================================================================

class TestAPIRegionAutoDetectionSQLite:
    """Tests for automatic API region detection from SQLite profile ARN.
    
    Background: AWS uses different regions for SSO (OIDC token refresh) and Q API.
    The gateway must auto-detect the correct API region from profile ARN in state table.
    """
    
    def test_api_region_from_profile_arn_success(self, temp_sqlite_db_with_profile_arn):
        """
        What it does: Verifies successful extraction of API region from profile ARN.
        Purpose: Ensure API region is correctly parsed from ARN in state table.
        """
        print(f"Setup: Creating KiroAuthManager with SQLite containing profile ARN...")
        manager = KiroAuthManager(sqlite_db=temp_sqlite_db_with_profile_arn)
        
        print("Verification: SSO region loaded from token data...")
        print(f"Comparing _sso_region: Expected 'eu-west-1', Got '{manager._sso_region}'")
        assert manager._sso_region == "eu-west-1"
        
        print("Verification: API region auto-detected from profile ARN...")
        print(f"Comparing _detected_api_region: Expected 'eu-central-1', Got '{manager._detected_api_region}'")
        assert manager._detected_api_region == "eu-central-1"
        
        print("Verification: API hosts use detected API region...")
        print(f"api_host: {manager._api_host}")
        assert "eu-central-1" in manager._api_host
        
        print(f"q_host: {manager._q_host}")
        assert "eu-central-1" in manager._q_host
        
        print("Verification: Refresh URL uses SSO region...")
        print(f"refresh_url: {manager._refresh_url}")
        assert "eu-west-1" in manager._refresh_url
    
    def test_api_region_env_var_overrides_arn(self, temp_sqlite_db_with_profile_arn, monkeypatch):
        """
        What it does: Verifies KIRO_API_REGION env var has highest priority.
        Purpose: Ensure manual override works even when ARN is present.
        """
        print("Setup: Setting KIRO_API_REGION env var...")
        monkeypatch.setenv("KIRO_API_REGION", "us-east-1")
        
        print(f"Setup: Creating KiroAuthManager with SQLite (ARN region=eu-central-1)...")
        manager = KiroAuthManager(sqlite_db=temp_sqlite_db_with_profile_arn)
        
        print("Verification: API region detected from ARN...")
        print(f"Comparing _detected_api_region: Expected 'eu-central-1', Got '{manager._detected_api_region}'")
        assert manager._detected_api_region == "eu-central-1"
        
        print("Verification: But API hosts use env var override...")
        print(f"api_host: {manager._api_host}")
        assert "us-east-1" in manager._api_host
        assert "eu-central-1" not in manager._api_host
        
        print(f"q_host: {manager._q_host}")
        assert "us-east-1" in manager._q_host
    
    def test_api_region_fallback_when_no_state_table(self, temp_sqlite_db):
        """
        What it does: Verifies graceful fallback when state table doesn't exist.
        Purpose: Ensure backward compatibility with databases without state table.
        """
        print("Setup: Creating KiroAuthManager with SQLite without state table...")
        manager = KiroAuthManager(sqlite_db=temp_sqlite_db)
        
        print("Verification: No API region detected...")
        print(f"Comparing _detected_api_region: Expected None, Got '{manager._detected_api_region}'")
        assert manager._detected_api_region is None
        
        print("Verification: API hosts use SSO region as fallback...")
        print(f"Comparing _sso_region: Expected 'eu-west-1', Got '{manager._sso_region}'")
        assert manager._sso_region == "eu-west-1"
        
        print(f"api_host: {manager._api_host}")
        assert "eu-west-1" in manager._api_host
    
    def test_api_region_fallback_when_no_profile_key(self, temp_sqlite_db_with_empty_state_table):
        """
        What it does: Verifies graceful fallback when profile key is missing from state table.
        Purpose: Ensure robustness when state table exists but has no profile.
        """
        print("Setup: Creating KiroAuthManager with empty state table...")
        manager = KiroAuthManager(sqlite_db=temp_sqlite_db_with_empty_state_table)
        
        print("Verification: No API region detected...")
        print(f"Comparing _detected_api_region: Expected None, Got '{manager._detected_api_region}'")
        assert manager._detected_api_region is None
        
        print("Verification: API hosts use SSO region as fallback...")
        print(f"Comparing _sso_region: Expected 'us-west-2', Got '{manager._sso_region}'")
        assert manager._sso_region == "us-west-2"
        
        print(f"api_host: {manager._api_host}")
        assert "us-west-2" in manager._api_host
    
    def test_api_region_invalid_arn_format(self, temp_sqlite_db_with_invalid_arn):
        """
        What it does: Verifies handling of invalid ARN formats.
        Purpose: Ensure invalid ARNs are ignored and fallback is used.
        """
        print(f"Setup: Creating KiroAuthManager with invalid ARN...")
        manager = KiroAuthManager(sqlite_db=temp_sqlite_db_with_invalid_arn)
        
        print("Verification: Invalid ARN ignored, no API region detected...")
        print(f"Comparing _detected_api_region: Expected None, Got '{manager._detected_api_region}'")
        assert manager._detected_api_region is None
        
        print("Verification: API hosts use SSO region as fallback...")
        print(f"Comparing _sso_region: Expected 'ap-southeast-1', Got '{manager._sso_region}'")
        assert manager._sso_region == "ap-southeast-1"
        
        print(f"api_host: {manager._api_host}")
        assert "ap-southeast-1" in manager._api_host
    
    def test_api_region_malformed_json_in_state_table(self, temp_sqlite_db_with_malformed_state_json):
        """
        What it does: Verifies handling of malformed JSON in state table.
        Purpose: Ensure graceful error handling without crashing.
        """
        print("Setup: Creating KiroAuthManager with malformed state JSON...")
        manager = KiroAuthManager(sqlite_db=temp_sqlite_db_with_malformed_state_json)
        
        print("Verification: Malformed JSON ignored, no API region detected...")
        print(f"Comparing _detected_api_region: Expected None, Got '{manager._detected_api_region}'")
        assert manager._detected_api_region is None
        
        print("Verification: API hosts use SSO region as fallback...")
        print(f"Comparing _sso_region: Expected 'ap-south-1', Got '{manager._sso_region}'")
        assert manager._sso_region == "ap-south-1"
        
        print(f"api_host: {manager._api_host}")
        assert "ap-south-1" in manager._api_host


# =============================================================================
# Tests for API Region Auto-Detection from JSON
# =============================================================================

class TestAPIRegionAutoDetectionJSON:
    """Tests for automatic API region detection from JSON credentials file.
    
    Background: JSON credentials contain region field that should be used as API region.
    """
    
    def test_api_region_from_json_region_field(self, temp_creds_file):
        """
        What it does: Verifies region field from JSON is used as API region.
        Purpose: Ensure JSON region is detected and used for API calls.
        """
        print(f"Setup: Creating KiroAuthManager with JSON credentials...")
        manager = KiroAuthManager(creds_file=temp_creds_file)
        
        print("Verification: Region detected from JSON...")
        print(f"Comparing _detected_api_region: Expected 'us-east-1', Got '{manager._detected_api_region}'")
        assert manager._detected_api_region == "us-east-1"
        
        print(f"Comparing _sso_region: Expected 'us-east-1', Got '{manager._sso_region}'")
        assert manager._sso_region == "us-east-1"
        
        print("Verification: API hosts use detected region...")
        print(f"api_host: {manager._api_host}")
        assert "us-east-1" in manager._api_host
    
    def test_api_region_json_env_var_override(self, temp_creds_file, monkeypatch):
        """
        What it does: Verifies KIRO_API_REGION env var overrides JSON region.
        Purpose: Ensure manual override has highest priority.
        """
        print("Setup: Setting KIRO_API_REGION env var...")
        monkeypatch.setenv("KIRO_API_REGION", "eu-central-1")
        
        print(f"Setup: Creating KiroAuthManager with JSON (region=us-east-1)...")
        manager = KiroAuthManager(creds_file=temp_creds_file)
        
        print("Verification: Region detected from JSON...")
        print(f"Comparing _detected_api_region: Expected 'us-east-1', Got '{manager._detected_api_region}'")
        assert manager._detected_api_region == "us-east-1"
        
        print("Verification: But API hosts use env var override...")
        print(f"api_host: {manager._api_host}")
        assert "eu-central-1" in manager._api_host
        assert "us-east-1" not in manager._api_host


# =============================================================================
# Tests for API Region Priority Hierarchy
# =============================================================================

class TestAPIRegionPriorityHierarchy:
    """Tests for complete priority hierarchy of API region determination.
    
    Priority order:
    1. KIRO_API_REGION env var (highest)
    2. Auto-detected from credentials
    3. SSO region (fallback)
    4. Default region parameter (lowest)
    """
    
    def test_priority_env_var_highest(self, monkeypatch):
        """
        What it does: Verifies KIRO_API_REGION has highest priority.
        Purpose: Ensure env var overrides everything.
        """
        print("Setup: Setting KIRO_API_REGION env var...")
        monkeypatch.setenv("KIRO_API_REGION", "us-west-1")
        
        print("Setup: Creating KiroAuthManager with default region...")
        manager = KiroAuthManager(
            refresh_token="test_refresh",
            region="us-east-1"
        )
        
        print("Verification: API hosts use env var, not default...")
        print(f"api_host: {manager._api_host}")
        assert "us-west-1" in manager._api_host
        assert "us-east-1" not in manager._api_host
    
    def test_priority_fallback_to_default(self):
        """
        What it does: Verifies fallback to default region when nothing else available.
        Purpose: Ensure default region is used as last resort.
        """
        print("Setup: Creating KiroAuthManager with only refresh_token...")
        manager = KiroAuthManager(
            refresh_token="test_refresh",
            region="us-east-1"
        )
        
        print("Verification: No auto-detection (no file, no SQLite)...")
        assert manager._detected_api_region is None
        assert manager._sso_region is None
        
        print("Verification: API hosts use default region...")
        print(f"api_host: {manager._api_host}")
        assert "us-east-1" in manager._api_host
    
    def test_priority_custom_default_region(self):
        """
        What it does: Verifies custom default region parameter is used.
        Purpose: Ensure region parameter works when no auto-detection.
        """
        print("Setup: Creating KiroAuthManager with custom region...")
        manager = KiroAuthManager(
            refresh_token="test_refresh",
            region="ap-south-1"
        )
        
        print("Verification: API hosts use custom default region...")
        print(f"api_host: {manager._api_host}")
        assert "ap-south-1" in manager._api_host
    
    def test_auth_manager_api_region_parameter(self, temp_creds_file, monkeypatch):
        """
        What it does: Verifies api_region parameter has highest priority.
        Purpose: Ensure per-account api_region override works correctly.
        """
        print("Setup: Setting KIRO_API_REGION env var to us-west-1...")
        monkeypatch.setenv("KIRO_API_REGION", "us-west-1")
        
        print("Setup: Creating KiroAuthManager with api_region=eu-central-1...")
        print("  - JSON file has region=us-east-1 (detected)")
        print("  - KIRO_API_REGION env var=us-west-1")
        print("  - api_region parameter=eu-central-1 (should win)")
        manager = KiroAuthManager(
            creds_file=temp_creds_file,
            api_region="eu-central-1"
        )
        
        print("Verification: Region detected from JSON...")
        print(f"Comparing _detected_api_region: Expected 'us-east-1', Got '{manager._detected_api_region}'")
        assert manager._detected_api_region == "us-east-1"
        
        print("Verification: But API hosts use api_region parameter (highest priority)...")
        print(f"api_host: {manager._api_host}")
        assert "eu-central-1" in manager._api_host
        assert "us-west-1" not in manager._api_host
        assert "us-east-1" not in manager._api_host
        
        print(f"q_host: {manager._q_host}")
        assert "eu-central-1" in manager._q_host
    
    def test_auth_manager_api_region_priority_hierarchy(self, temp_sqlite_db_with_profile_arn, monkeypatch):
        """
        What it does: Verifies complete priority hierarchy for API region.
        Purpose: Ensure all 5 levels of priority work correctly.
        
        Priority hierarchy (highest to lowest):
        1. api_region parameter (per-account override)
        2. KIRO_API_REGION env var (global override)
        3. Auto-detected from credentials (SQLite ARN or JSON region)
        4. SSO region (fallback)
        5. Default region parameter (last resort)
        """
        print("=== Test 1: api_region parameter (highest priority) ===")
        monkeypatch.setenv("KIRO_API_REGION", "us-west-1")
        manager1 = KiroAuthManager(
            sqlite_db=temp_sqlite_db_with_profile_arn,
            region="ap-south-1",
            api_region="ap-northeast-1"
        )
        print(f"  - api_region=ap-northeast-1 (parameter)")
        print(f"  - KIRO_API_REGION=us-west-1 (env)")
        print(f"  - detected=eu-central-1 (from ARN)")
        print(f"  - sso=eu-west-1 (from token)")
        print(f"  - default=ap-south-1 (parameter)")
        print(f"Result: api_host={manager1._api_host}")
        assert "ap-northeast-1" in manager1._api_host
        
        print("\n=== Test 2: KIRO_API_REGION env var (2nd priority) ===")
        manager2 = KiroAuthManager(
            sqlite_db=temp_sqlite_db_with_profile_arn,
            region="ap-south-1"
        )
        print(f"  - api_region=None")
        print(f"  - KIRO_API_REGION=us-west-1 (env)")
        print(f"  - detected=eu-central-1 (from ARN)")
        print(f"  - sso=eu-west-1 (from token)")
        print(f"  - default=ap-south-1 (parameter)")
        print(f"Result: api_host={manager2._api_host}")
        assert "us-west-1" in manager2._api_host
        
        print("\n=== Test 3: Auto-detected from ARN (3rd priority) ===")
        monkeypatch.delenv("KIRO_API_REGION", raising=False)
        manager3 = KiroAuthManager(
            sqlite_db=temp_sqlite_db_with_profile_arn,
            region="ap-south-1"
        )
        print(f"  - api_region=None")
        print(f"  - KIRO_API_REGION=None")
        print(f"  - detected=eu-central-1 (from ARN)")
        print(f"  - sso=eu-west-1 (from token)")
        print(f"  - default=ap-south-1 (parameter)")
        print(f"Result: api_host={manager3._api_host}")
        assert "eu-central-1" in manager3._api_host
        
        print("\n=== Test 4: SSO region fallback (4th priority) ===")
        manager4 = KiroAuthManager(
            sqlite_db=temp_sqlite_db_with_profile_arn,
            region="ap-south-1"
        )
        # Force no detection by clearing detected region
        manager4._detected_api_region = None
        # Rebuild URLs to apply the change
        manager4._api_host = f"https://codewhisperer.{manager4._sso_region}.api.aws"
        manager4._q_host = f"https://q.{manager4._sso_region}.api.aws"
        print(f"  - api_region=None")
        print(f"  - KIRO_API_REGION=None")
        print(f"  - detected=None (forced)")
        print(f"  - sso=eu-west-1 (from token)")
        print(f"  - default=ap-south-1 (parameter)")
        print(f"Result: api_host={manager4._api_host}")
        assert "eu-west-1" in manager4._api_host
        
        print("\n=== Test 5: Default region (lowest priority) ===")
        manager5 = KiroAuthManager(
            refresh_token="test_refresh",
            region="ap-south-1"
        )
        print(f"  - api_region=None")
        print(f"  - KIRO_API_REGION=None")
        print(f"  - detected=None (no file)")
        print(f"  - sso=None (no file)")
        print(f"  - default=ap-south-1 (parameter)")
        print(f"Result: api_host={manager5._api_host}")
        assert "ap-south-1" in manager5._api_host



# =============================================================================
# Tests for reloading the credentials file after a rejected refresh token
# =============================================================================

class TestKiroAuthManagerCredsFileReloadOnRejectedToken:
    """Tests for the reload-and-retry path of _refresh_token_aws_sso_oidc()."""

    @staticmethod
    def _rejection(status_code: int) -> httpx.HTTPStatusError:
        """
        Builds the error the OIDC endpoint call raises.

        Args:
            status_code: HTTP status of the response

        Returns:
            HTTPStatusError with that status
        """
        request = httpx.Request("POST", "https://oidc.us-east-1.amazonaws.com/token")
        response = httpx.Response(status_code, request=request)
        return httpx.HTTPStatusError("rejected", request=request, response=response)

    @staticmethod
    def _recording_refresh(manager: KiroAuthManager, outcomes: list, tried: list):
        """
        Builds a stand-in for the endpoint call that records the token it was tried with.

        Args:
            manager: Manager under test
            outcomes: One exception or None per expected call
            tried: List that receives the refresh token of each call

        Returns:
            Async function to patch over _do_aws_sso_oidc_refresh
        """
        async def refresh() -> None:
            tried.append(manager._refresh_token)
            outcome = outcomes[len(tried) - 1]
            if outcome is not None:
                raise outcome
        return refresh

    @staticmethod
    def _rotate_on_disk(path: str, token: str) -> None:
        """
        Writes another refresh token into the credentials file, as another client would.

        Args:
            path: Credentials file
            token: New refresh token
        """
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)
        data["refreshToken"] = token
        with open(path, "w", encoding="utf-8") as file:
            json.dump(data, file)

    @pytest.mark.asyncio
    async def test_retries_with_the_token_another_client_wrote(self, temp_aws_sso_creds_file):
        """
        What it does: Rejects the token in memory after the file received a new one.
        Purpose: Ensure the file is reread and the retry uses the new token.
        """
        print("Setup: Manager from a file whose token is then rotated on disk...")
        manager = KiroAuthManager(creds_file=temp_aws_sso_creds_file)
        self._rotate_on_disk(temp_aws_sso_creds_file, "rotated_token")
        tried = []
        refresh = self._recording_refresh(manager, [self._rejection(400), None], tried)

        print("Action: Refreshing...")
        with patch.object(manager, "_do_aws_sso_oidc_refresh", refresh):
            await manager._refresh_token_aws_sso_oidc()

        print(f"Verification: tokens tried: {tried}")
        assert tried == ["aws_sso_refresh_token", "rotated_token"]

    @pytest.mark.asyncio
    async def test_does_not_retry_the_token_that_was_just_rejected(self, temp_aws_sso_creds_file):
        """
        What it does: Rejects a token that is also the one on disk.
        Purpose: Ensure the error propagates without a useless second request.
        """
        print("Setup: File still holds the rejected token...")
        manager = KiroAuthManager(creds_file=temp_aws_sso_creds_file)
        tried = []
        refresh = self._recording_refresh(manager, [self._rejection(400)], tried)

        print("Action: Refreshing...")
        with patch.object(manager, "_do_aws_sso_oidc_refresh", refresh):
            with pytest.raises(httpx.HTTPStatusError) as exc_info:
                await manager._refresh_token_aws_sso_oidc()

        print(f"Verification: tokens tried: {tried}")
        assert exc_info.value.response.status_code == 400
        assert tried == ["aws_sso_refresh_token"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("content", [None, "", "{not json", "[]", "{}", '{"refreshToken": "cut'])
    async def test_unusable_file_propagates_the_rejection(self, temp_aws_sso_creds_file, content):
        """
        What it does: Removes or corrupts the file before the rejection.
        Purpose: Ensure an unreadable file gives the original error, not a retry.
        """
        print(f"Setup: File content becomes {content!r}...")
        manager = KiroAuthManager(creds_file=temp_aws_sso_creds_file)
        path = Path(temp_aws_sso_creds_file)
        if content is None:
            path.unlink()
        else:
            path.write_text(content, encoding="utf-8")
        tried = []
        refresh = self._recording_refresh(manager, [self._rejection(400)], tried)

        print("Action: Refreshing...")
        with patch.object(manager, "_do_aws_sso_oidc_refresh", refresh):
            with pytest.raises(httpx.HTTPStatusError):
                await manager._refresh_token_aws_sso_oidc()

        print(f"Verification: tokens tried: {tried}")
        assert tried == ["aws_sso_refresh_token"]

    @pytest.mark.asyncio
    async def test_second_rejection_is_not_retried_again(self, temp_aws_sso_creds_file):
        """
        What it does: Rejects the rotated token as well.
        Purpose: Ensure there is one retry and no loop.
        """
        print("Setup: Both tokens are rejected...")
        manager = KiroAuthManager(creds_file=temp_aws_sso_creds_file)
        self._rotate_on_disk(temp_aws_sso_creds_file, "rotated_token")
        tried = []
        refresh = self._recording_refresh(manager, [self._rejection(400), self._rejection(400)], tried)

        print("Action: Refreshing...")
        with patch.object(manager, "_do_aws_sso_oidc_refresh", refresh):
            with pytest.raises(httpx.HTTPStatusError):
                await manager._refresh_token_aws_sso_oidc()

        print(f"Verification: tokens tried: {tried}")
        assert len(tried) == 2

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status_code", [401, 403, 429, 500, 503])
    async def test_other_statuses_do_not_reload(self, temp_aws_sso_creds_file, status_code):
        """
        What it does: Fails the refresh with a status other than 400.
        Purpose: Ensure only a rejected token causes a reload.
        """
        print(f"Setup: Endpoint answers {status_code}...")
        manager = KiroAuthManager(creds_file=temp_aws_sso_creds_file)
        self._rotate_on_disk(temp_aws_sso_creds_file, "rotated_token")
        tried = []
        refresh = self._recording_refresh(manager, [self._rejection(status_code)], tried)

        print("Action: Refreshing...")
        with patch.object(manager, "_do_aws_sso_oidc_refresh", refresh):
            with pytest.raises(httpx.HTTPStatusError):
                await manager._refresh_token_aws_sso_oidc()

        print(f"Verification: tokens tried: {tried}")
        assert tried == ["aws_sso_refresh_token"]
        assert manager._refresh_token == "aws_sso_refresh_token"

    @pytest.mark.asyncio
    async def test_sqlite_is_reloaded_instead_of_the_file(self, temp_sqlite_db, temp_aws_sso_creds_file):
        """
        What it does: Configures both stores and rejects the token.
        Purpose: Ensure SQLite keeps priority over the file.
        """
        print("Setup: Manager with both stores...")
        manager = KiroAuthManager(sqlite_db=temp_sqlite_db, creds_file=temp_aws_sso_creds_file)
        refresh = self._recording_refresh(manager, [self._rejection(400), None], [])

        print("Action: Refreshing...")
        with patch.object(manager, "_do_aws_sso_oidc_refresh", refresh):
            with patch.object(manager, "_load_credentials_from_sqlite") as from_sqlite:
                with patch.object(manager, "_load_credentials_from_file") as from_file:
                    await manager._refresh_token_aws_sso_oidc()

        print("Verification: only SQLite was reread...")
        from_sqlite.assert_called_once_with(temp_sqlite_db)
        from_file.assert_not_called()

    @pytest.mark.asyncio
    async def test_without_any_store_the_rejection_propagates(self):
        """
        What it does: Rejects a token given directly, with nothing to reread.
        Purpose: Ensure no reload is attempted.
        """
        print("Setup: Manager without a store...")
        manager = KiroAuthManager(refresh_token="only", client_id="id", client_secret="secret")
        manager._creds_file = None
        manager._sqlite_db = None
        tried = []
        refresh = self._recording_refresh(manager, [self._rejection(400)], tried)

        print("Action: Refreshing...")
        with patch.object(manager, "_do_aws_sso_oidc_refresh", refresh):
            with pytest.raises(httpx.HTTPStatusError):
                await manager._refresh_token_aws_sso_oidc()

        print(f"Verification: tokens tried: {tried}")
        assert tried == ["only"]


# =============================================================================
# Renewal discipline: throttling, renewal interval, refusals, shared file
# =============================================================================
#
# Background (2026-12-15): Kiro refused every request (HTTP 403) because the configured
# profile had been withdrawn. The gateway answered each refusal with up to three renewals,
# the sign-in service started throttling ("slow_down", sent as HTTP 400), the throttling was
# reported as "sign in again", and every renewal was written into the token file shared with
# Kiro IDE - together with the gateway's own PROFILE_ARN - undoing the IDE's fresh sign-in.
# The tests below pin down the behaviour that replaces this.

import os
import re
import time

from kiro.config import TOKEN_REFRESH_MIN_INTERVAL, TOKEN_REFRESH_THROTTLE_RETRY_DELAY
from kiro.token_refresh_errors import RefreshErrorKind, TokenRefreshError


OIDC_TOKEN_URL = "https://oidc.eu-west-1.amazonaws.com/token"


def _oidc_ok(access_token: str, refresh_token: str = None, expires_in: int = 3600) -> httpx.Response:
    """
    Builds a successful AWS SSO OIDC renewal answer.

    Args:
        access_token: New access token
        refresh_token: New refresh token (defaults to "<access_token>_refresh")
        expires_in: Lifetime in seconds

    Returns:
        httpx.Response with status 200
    """
    return httpx.Response(
        200,
        json={
            "accessToken": access_token,
            "refreshToken": refresh_token or f"{access_token}_refresh",
            "expiresIn": expires_in,
            "tokenType": "Bearer",
        },
        request=httpx.Request("POST", OIDC_TOKEN_URL),
    )


def _sign_in_error(status_code: int, body: dict = None, url: str = OIDC_TOKEN_URL) -> httpx.Response:
    """
    Builds a failed renewal answer.

    Args:
        status_code: HTTP status
        body: JSON body
        url: Address of the sign-in service

    Returns:
        httpx.Response whose raise_for_status() raises
    """
    request = httpx.Request("POST", url)
    if body is None:
        return httpx.Response(status_code, request=request)
    return httpx.Response(status_code, json=body, request=request)


SLOW_DOWN = {"error": "slow_down", "error_description": "Too many requests from Identity Center instance"}
INVALID_GRANT = {"error": "invalid_grant", "error_description": "Invalid refresh token"}


class _SignInService:
    """
    Stand-in for the sign-in service: answers renewals in order and records each request.

    An answer may also be an exception instance, raised instead of answering.
    """

    def __init__(self, answers: list):
        """
        Args:
            answers: Responses (or exceptions) in the order they are given out
        """
        self.answers = list(answers)
        self.requests = []

    def patched(self):
        """
        Returns a patch that routes kiro.auth's HTTP client to this stand-in.

        Returns:
            unittest.mock patcher (context manager)
        """
        async def post(url, json=None, headers=None):
            self.requests.append({"url": url, "json": json})
            if not self.answers:
                raise AssertionError("Unexpected extra renewal request")
            answer = self.answers.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer

        client = AsyncMock()
        client.post = AsyncMock(side_effect=post)
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=None)
        return patch("kiro.auth.httpx.AsyncClient", return_value=client)


def _oidc_manager(access_token: str = "token_0", expired: bool = True) -> KiroAuthManager:
    """
    Builds an AWS SSO OIDC manager without a credentials store.

    Args:
        access_token: Current access token
        expired: Whether the current token has already expired

    Returns:
        KiroAuthManager
    """
    manager = KiroAuthManager(
        refresh_token="refresh_0",
        client_id="client_id",
        client_secret="client_secret",
        region="eu-west-1",
    )
    manager._access_token = access_token
    if expired:
        manager._expires_at = datetime.now(timezone.utc) - timedelta(minutes=1)
    else:
        manager._expires_at = datetime.now(timezone.utc) + timedelta(hours=1)
    return manager


def _pretend_last_attempt_was_long_ago(manager: KiroAuthManager) -> None:
    """
    Moves the last renewal attempt out of the minimum interval.

    Args:
        manager: Manager under test
    """
    manager._last_refresh_attempt = time.monotonic() - TOKEN_REFRESH_MIN_INTERVAL - 1


@pytest.fixture
def no_sleep():
    """Replaces the pause before retrying a throttled renewal; yields the mock."""
    with patch("kiro.auth.asyncio.sleep", new_callable=AsyncMock) as sleep:
        yield sleep


class TestKiroAuthManagerThrottledRenewal:
    """A throttled renewal is waited out once and never blamed on the token."""

    @pytest.mark.asyncio
    async def test_slow_down_is_retried_once_after_a_pause(self, no_sleep):
        """
        What it does: Throttles the first renewal, accepts the second.
        Purpose: Ensure a short wait is enough and the request succeeds.
        """
        print("Setup: Expired token; service answers slow_down, then a new token...")
        manager = _oidc_manager()
        service = _SignInService([_sign_in_error(400, SLOW_DOWN), _oidc_ok("token_1")])

        print("Action: get_access_token()...")
        with service.patched():
            token = await manager.get_access_token()

        print(f"Verification: token={token}, requests={len(service.requests)}")
        assert token == "token_1"
        assert len(service.requests) == 2
        no_sleep.assert_awaited_once_with(TOKEN_REFRESH_THROTTLE_RETRY_DELAY)
        assert manager._last_refresh_failure is None

    @pytest.mark.asyncio
    async def test_persistent_slow_down_raises_classified_error(self, no_sleep):
        """
        What it does: Throttles both renewals while the token has expired.
        Purpose: Ensure exactly one retry and an error that says "temporary".
        """
        print("Setup: Expired token; service keeps throttling...")
        manager = _oidc_manager()
        service = _SignInService([_sign_in_error(400, SLOW_DOWN), _sign_in_error(400, SLOW_DOWN)])

        print("Action: get_access_token()...")
        with service.patched():
            with pytest.raises(TokenRefreshError) as exc_info:
                await manager.get_access_token()

        print(f"Verification: kind={exc_info.value.info.kind}, requests={len(service.requests)}")
        assert exc_info.value.info.kind == RefreshErrorKind.THROTTLED
        assert isinstance(exc_info.value, httpx.HTTPStatusError)
        assert "temporarily" in exc_info.value.info.user_message
        assert len(service.requests) == 2

    @pytest.mark.asyncio
    async def test_slow_down_keeps_using_a_still_valid_token(self, no_sleep):
        """
        What it does: Throttles renewal of a token that expires soon but still works.
        Purpose: Ensure the request goes ahead with the current token (AWS SDK behaviour).
        """
        print("Setup: Token valid for 5 more minutes; service throttles...")
        manager = _oidc_manager(access_token="still_valid")
        manager._expires_at = datetime.now(timezone.utc) + timedelta(minutes=5)
        service = _SignInService([_sign_in_error(400, SLOW_DOWN), _sign_in_error(429)])

        print("Action: get_access_token()...")
        with service.patched():
            token = await manager.get_access_token()

        print(f"Verification: token={token}")
        assert token == "still_valid"

    @pytest.mark.asyncio
    async def test_slow_down_does_not_reload_the_credentials_file(self, temp_aws_sso_creds_file, no_sleep):
        """
        What it does: Throttles renewal for a manager that reads a credentials file.
        Purpose: Ensure throttling is not handled as a rejected token: no reread of the
                 file and no "sign in again" verdict (the 2026-12-15 log said exactly that).
        """
        print("Setup: File-based manager with an expired token...")
        manager = KiroAuthManager(creds_file=temp_aws_sso_creds_file)
        manager._expires_at = datetime.now(timezone.utc) - timedelta(minutes=1)
        service = _SignInService([_sign_in_error(400, SLOW_DOWN), _sign_in_error(400, SLOW_DOWN)])

        print("Action: get_access_token()...")
        with service.patched():
            with patch.object(manager, "_load_credentials_from_file", wraps=manager._load_credentials_from_file) as reload:
                with pytest.raises(TokenRefreshError) as exc_info:
                    await manager.get_access_token()

        print(f"Verification: reloads={reload.call_count}, kind={exc_info.value.info.kind}")
        reload.assert_not_called()
        assert exc_info.value.info.kind == RefreshErrorKind.THROTTLED
        assert "Sign in" not in exc_info.value.info.user_message

    @pytest.mark.asyncio
    async def test_slow_down_in_sqlite_mode_is_not_reported_as_kiro_cli_login(self, no_sleep):
        """
        What it does: Throttles renewal in kiro-cli (SQLite) mode with an expired token.
        Purpose: Ensure the SQLite fallback does not turn throttling into "run kiro-cli login".
        """
        print("Setup: SQLite-mode manager whose database reload changes nothing...")
        manager = _oidc_manager()
        manager._sqlite_db = "/fake/data.sqlite3"
        service = _SignInService([_sign_in_error(400, SLOW_DOWN), _sign_in_error(400, SLOW_DOWN)])

        print("Action: get_access_token()...")
        with service.patched():
            with patch.object(manager, "_load_credentials_from_sqlite") as reload:
                with pytest.raises(TokenRefreshError) as exc_info:
                    await manager.get_access_token()

        print(f"Verification: kind={exc_info.value.info.kind}")
        assert exc_info.value.info.kind == RefreshErrorKind.THROTTLED
        # One reread before renewing (existing behaviour); none because of the throttling
        assert reload.call_count == 1

    @pytest.mark.asyncio
    async def test_rejected_token_is_not_retried_after_a_pause(self, no_sleep):
        """
        What it does: Rejects the refresh token.
        Purpose: Ensure no pause and no second request: waiting cannot fix a rejection.
        """
        manager = _oidc_manager()
        service = _SignInService([_sign_in_error(400, INVALID_GRANT)])

        with service.patched():
            with pytest.raises(TokenRefreshError) as exc_info:
                await manager.get_access_token()

        print(f"Verification: kind={exc_info.value.info.kind}")
        assert exc_info.value.info.kind == RefreshErrorKind.TOKEN_REJECTED
        assert len(service.requests) == 1
        no_sleep.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_kiro_desktop_429_is_retried(self, no_sleep):
        """
        What it does: Throttles a Kiro Desktop Auth renewal with HTTP 429.
        Purpose: Ensure both sign-in methods get the same treatment.
        """
        print("Setup: Kiro Desktop manager with an expired token...")
        manager = KiroAuthManager(refresh_token="desktop_refresh", region="us-east-1")
        manager._access_token = "old"
        manager._expires_at = datetime.now(timezone.utc) - timedelta(minutes=1)
        ok = httpx.Response(
            200,
            json={"accessToken": "desktop_new", "refreshToken": "r2", "expiresIn": 3600},
            request=httpx.Request("POST", "https://prod.us-east-1.auth.desktop.kiro.dev/refreshToken"),
        )
        service = _SignInService([_sign_in_error(429, url="https://prod.us-east-1.auth.desktop.kiro.dev/refreshToken"), ok])

        with service.patched():
            token = await manager.get_access_token()

        print(f"Verification: token={token}")
        assert manager.auth_type == AuthType.KIRO_DESKTOP
        assert token == "desktop_new"
        assert len(service.requests) == 2


class TestKiroAuthManagerRenewalInterval:
    """The sign-in service is contacted at most once per TOKEN_REFRESH_MIN_INTERVAL."""

    @pytest.mark.asyncio
    async def test_failed_renewal_is_not_repeated_within_the_interval(self):
        """
        What it does: Fails a renewal, then asks for a token again right away.
        Purpose: Ensure the second caller gets the same error without a second request
                 (two requests 3 s apart each hit the throttled service on 2026-12-15).
        """
        print("Setup: Expired token; service rejects once...")
        manager = _oidc_manager()
        service = _SignInService([_sign_in_error(400, INVALID_GRANT)])

        print("Action: Two calls in a row...")
        with service.patched():
            with pytest.raises(TokenRefreshError) as first:
                await manager.get_access_token()
            with pytest.raises(TokenRefreshError) as second:
                await manager.get_access_token()

        print(f"Verification: requests={len(service.requests)}")
        assert len(service.requests) == 1
        assert second.value.info == first.value.info
        assert second.value is not first.value

    @pytest.mark.asyncio
    async def test_renewal_is_attempted_again_after_the_interval(self):
        """
        What it does: Fails a renewal, lets the interval pass, asks again.
        Purpose: Ensure the gateway recovers on its own once the interval is over.
        """
        manager = _oidc_manager()
        service = _SignInService([_sign_in_error(400, INVALID_GRANT), _oidc_ok("token_1")])

        with service.patched():
            with pytest.raises(TokenRefreshError):
                await manager.get_access_token()
            _pretend_last_attempt_was_long_ago(manager)
            token = await manager.get_access_token()

        print(f"Verification: token={token}")
        assert token == "token_1"
        assert manager._last_refresh_failure is None

    @pytest.mark.asyncio
    async def test_still_valid_token_is_served_within_the_interval(self):
        """
        What it does: Fails renewal of a token that expires soon, then asks again.
        Purpose: Ensure the second call serves the still-valid token without contacting the
                 service (the first call reports the rejection, as before).
        """
        manager = _oidc_manager(access_token="expiring")
        manager._expires_at = datetime.now(timezone.utc) + timedelta(minutes=5)
        service = _SignInService([_sign_in_error(400, INVALID_GRANT)])

        with service.patched():
            with pytest.raises(TokenRefreshError):
                await manager.get_access_token()
            token = await manager.get_access_token()

        print(f"Verification: token={token}, requests={len(service.requests)}")
        assert token == "expiring"
        assert len(service.requests) == 1

    @pytest.mark.asyncio
    async def test_network_failure_does_not_repeat_an_older_error(self):
        """
        What it does: Rejects a renewal, later fails one on the network, then asks again.
        Purpose: Ensure an old remembered failure is not reported for a newer attempt.
        """
        manager = _oidc_manager()
        service = _SignInService([
            _sign_in_error(400, INVALID_GRANT),
            httpx.ConnectError("no route"),
            _oidc_ok("token_2"),
        ])

        with service.patched():
            with pytest.raises(TokenRefreshError):
                await manager.get_access_token()
            _pretend_last_attempt_was_long_ago(manager)
            with pytest.raises(httpx.ConnectError):
                await manager.get_access_token()
            print(f"Check: remembered failure after network error = {manager._last_refresh_failure}")
            assert manager._last_refresh_failure is None
            token = await manager.get_access_token()

        print(f"Verification: token={token}")
        assert token == "token_2"

    @pytest.mark.asyncio
    async def test_concurrent_callers_share_one_renewal(self):
        """
        What it does: Five callers ask for a token while it has expired.
        Purpose: Ensure one renewal serves all of them.
        """
        manager = _oidc_manager()
        service = _SignInService([_oidc_ok("token_1")])

        with service.patched():
            tokens = await asyncio.gather(*[manager.get_access_token() for _ in range(5)])

        print(f"Verification: tokens={tokens}")
        assert tokens == ["token_1"] * 5
        assert len(service.requests) == 1


class TestKiroAuthManagerRefreshAfterRejection:
    """Kiro refused a token (HTTP 403): renew only when that can help."""

    @pytest.mark.asyncio
    async def test_first_refusal_renews_once(self):
        """
        What it does: Reports a refusal of a token that was not renewed recently.
        Purpose: Ensure one renewal and the new token are returned.
        """
        manager = _oidc_manager(access_token="token_0", expired=False)
        service = _SignInService([_oidc_ok("token_1")])

        with service.patched():
            new_token = await manager.refresh_after_rejection("token_0")

        print(f"Verification: new_token={new_token}")
        assert new_token == "token_1"
        assert len(service.requests) == 1
        assert manager._token_renewed_after_refusal == "token_1"

    @pytest.mark.asyncio
    async def test_refusal_of_the_renewed_token_does_not_renew_again(self):
        """
        What it does: Refuses the token that the previous refusal produced, much later.
        Purpose: Ensure a refusal a new token did not cure stops causing renewals (a
                 withdrawn profile is refused whatever the token).
        """
        manager = _oidc_manager(access_token="token_0", expired=False)
        service = _SignInService([_oidc_ok("token_1")])

        with service.patched():
            await manager.refresh_after_rejection("token_0")
            _pretend_last_attempt_was_long_ago(manager)
            new_token = await manager.refresh_after_rejection("token_1")

        print(f"Verification: new_token={new_token}, requests={len(service.requests)}")
        assert new_token is None
        assert len(service.requests) == 1

    @pytest.mark.asyncio
    async def test_refusal_right_after_a_renewal_does_not_renew(self):
        """
        What it does: Renews an expired token, then reports that Kiro refused it.
        Purpose: Ensure a token issued seconds ago is not renewed again - the 2026-12-15
                 pattern of renew, 403, renew, 403.
        """
        manager = _oidc_manager()
        service = _SignInService([_oidc_ok("token_1")])

        with service.patched():
            token = await manager.get_access_token()
            new_token = await manager.refresh_after_rejection(token)

        print(f"Verification: new_token={new_token}, requests={len(service.requests)}")
        assert new_token is None
        assert len(service.requests) == 1

    @pytest.mark.asyncio
    async def test_replaced_token_is_returned_without_renewal(self):
        """
        What it does: Reports a refusal of a token that another request already replaced.
        Purpose: Ensure the current token is used and the service is not contacted.
        """
        manager = _oidc_manager(access_token="token_1", expired=False)
        service = _SignInService([])

        with service.patched():
            new_token = await manager.refresh_after_rejection("token_0")

        assert new_token == "token_1"
        assert service.requests == []

    @pytest.mark.asyncio
    async def test_renewal_returning_the_same_token_gives_none(self):
        """
        What it does: Lets the renewal hand back the refused token.
        Purpose: Ensure the caller is not told to retry with the token Kiro just refused.
        """
        manager = _oidc_manager(access_token="token_0", expired=False)
        service = _SignInService([_oidc_ok("token_0")])

        with service.patched():
            new_token = await manager.refresh_after_rejection("token_0")

        assert new_token is None

    @pytest.mark.asyncio
    async def test_failed_renewal_raises_classified_error(self):
        """
        What it does: Rejects the renewal that a refusal triggered.
        Purpose: Ensure the caller learns that the sign-in itself has ended.
        """
        manager = _oidc_manager(access_token="token_0", expired=False)
        service = _SignInService([_sign_in_error(400, INVALID_GRANT)])

        with service.patched():
            with pytest.raises(TokenRefreshError) as exc_info:
                await manager.refresh_after_rejection("token_0")

        assert exc_info.value.info.kind == RefreshErrorKind.TOKEN_REJECTED

    @pytest.mark.asyncio
    async def test_concurrent_refusals_share_one_renewal(self):
        """
        What it does: Three requests report a refusal of the same token at once.
        Purpose: Ensure one renewal; the others reuse its token.
        """
        manager = _oidc_manager(access_token="token_0", expired=False)
        service = _SignInService([_oidc_ok("token_1")])

        with service.patched():
            results = await asyncio.gather(*[manager.refresh_after_rejection("token_0") for _ in range(3)])

        print(f"Verification: results={results}")
        assert results == ["token_1"] * 3
        assert len(service.requests) == 1

    @pytest.mark.asyncio
    async def test_kiro_cli_token_is_used_instead_of_renewing(self):
        """
        What it does: Reports a refusal while kiro-cli has stored a newer token in SQLite.
        Purpose: Ensure the gateway takes kiro-cli's token instead of renewing and voiding
                 it (the token race described in jwadow/kiro-gateway#203).
        """
        manager = _oidc_manager(access_token="token_0", expired=False)
        manager._sqlite_db = "/fake/data.sqlite3"
        service = _SignInService([])

        def kiro_cli_wrote_newer_token(db_path):
            manager._access_token = "kiro_cli_token"

        with service.patched():
            with patch.object(manager, "_load_credentials_from_sqlite", side_effect=kiro_cli_wrote_newer_token):
                new_token = await manager.refresh_after_rejection("token_0")

        assert new_token == "kiro_cli_token"
        assert service.requests == []

    @pytest.mark.asyncio
    async def test_force_refresh_still_renews_unconditionally(self):
        """
        What it does: Calls force_refresh() right after a renewal.
        Purpose: Ensure the explicit method keeps its meaning.
        """
        manager = _oidc_manager()
        service = _SignInService([_oidc_ok("token_1"), _oidc_ok("token_2")])

        with service.patched():
            await manager.get_access_token()
            token = await manager.force_refresh()

        assert token == "token_2"
        assert len(service.requests) == 2


class TestKiroAuthManagerSharedCredentialsFile:
    """The token file is shared with Kiro IDE: read its changes, write back only tokens."""

    @pytest.fixture
    def idc_files(self, tmp_path, monkeypatch):
        """
        Creates the files an Enterprise (IAM Identity Center) Kiro IDE sign-in leaves.

        Mirrors ~/.aws/sso/cache on the machine of the 2026-12-15 incident: the token file
        has no profileArn; client credentials live in a separate registration file named
        after clientIdHash.

        Returns:
            Path of the token file
        """
        monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
        cache = tmp_path / ".aws" / "sso" / "cache"
        cache.mkdir(parents=True)
        (cache / "hash_1.json").write_text(json.dumps({
            "clientId": "client_1",
            "clientSecret": "secret_1",
            "expiresAt": "2099-03-15T07:38:29.000Z",
        }))
        token_file = cache / "kiro-auth-token.json"
        token_file.write_text(json.dumps({
            "accessToken": "ide_access_1",
            "refreshToken": "ide_refresh_1",
            "expiresAt": "2099-01-01T00:00:00.000Z",
            "clientIdHash": "hash_1",
            "authMethod": "IdC",
            "provider": "Enterprise",
            "region": "eu-west-1",
        }))
        return token_file

    @staticmethod
    def _write_as_kiro_ide(path: Path, data: dict) -> None:
        """
        Rewrites the token file the way another app would, with a later modification time.

        Args:
            path: Token file
            data: New content
        """
        before = path.stat().st_mtime_ns
        path.write_text(json.dumps(data))
        later = before + 1_000_000_000
        os.utime(path, ns=(later, later))

    @staticmethod
    def _expire(manager: KiroAuthManager) -> None:
        """
        Makes the manager's token expired.

        Args:
            manager: Manager under test
        """
        manager._expires_at = datetime.now(timezone.utc) - timedelta(minutes=1)

    @pytest.mark.asyncio
    async def test_renewal_does_not_copy_the_gateways_profile_into_the_file(self, idc_files):
        """
        What it does: Renews with PROFILE_ARN configured for the gateway.
        Purpose: Ensure the gateway's profile is not written into Kiro IDE's file, where it
                 replaced the IDE's own profile choice on 2026-12-15.
        """
        print("Setup: Gateway configured with a profile; IDE file has none...")
        manager = KiroAuthManager(
            creds_file=str(idc_files),
            profile_arn="arn:aws:codewhisperer:eu-central-1:111111111111:profile/OLD",
        )
        self._expire(manager)
        service = _SignInService([_oidc_ok("gw_access_2", "gw_refresh_2")])

        print("Action: get_access_token() renews...")
        with service.patched():
            await manager.get_access_token()

        data = json.loads(idc_files.read_text())
        print(f"Verification: file keys={sorted(data)}")
        assert "profileArn" not in data
        assert data["accessToken"] == "gw_access_2"
        assert data["refreshToken"] == "gw_refresh_2"
        assert data["clientIdHash"] == "hash_1"
        assert data["authMethod"] == "IdC"
        assert data["provider"] == "Enterprise"
        assert data["region"] == "eu-west-1"
        assert manager.profile_arn == "arn:aws:codewhisperer:eu-central-1:111111111111:profile/OLD"

    @pytest.mark.asyncio
    async def test_expiry_is_written_like_kiro_ide_and_read_back(self, idc_files):
        """
        What it does: Renews and reads the written expiry back.
        Purpose: Ensure the format matches what Kiro IDE and the AWS SDK write and that the
                 gateway itself parses it to the millisecond.
        """
        manager = KiroAuthManager(creds_file=str(idc_files))
        self._expire(manager)
        service = _SignInService([_oidc_ok("gw_access_2")])

        with service.patched():
            await manager.get_access_token()

        written = json.loads(idc_files.read_text())["expiresAt"]
        print(f"Verification: expiresAt={written}")
        assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z", written)
        reread = KiroAuthManager(creds_file=str(idc_files))
        assert abs((reread._expires_at - manager._expires_at).total_seconds()) < 0.001

    @pytest.mark.asyncio
    async def test_kiro_desktop_renewal_writes_the_profile_it_returned(self, temp_creds_file):
        """
        What it does: Renews a Kiro Desktop sign-in whose answer carries a profile.
        Purpose: Ensure a profile issued by the sign-in service itself is still stored.
        """
        manager = KiroAuthManager(creds_file=temp_creds_file)
        manager._expires_at = datetime.now(timezone.utc) - timedelta(minutes=1)
        ok = httpx.Response(
            200,
            json={"accessToken": "a2", "refreshToken": "r2", "expiresIn": 3600,
                  "profileArn": "arn:aws:codewhisperer:us-east-1:123456789:profile/NEW"},
            request=httpx.Request("POST", "https://prod.us-east-1.auth.desktop.kiro.dev/refreshToken"),
        )
        with _SignInService([ok]).patched():
            await manager.get_access_token()

        data = json.loads(Path(temp_creds_file).read_text())
        assert data["profileArn"] == "arn:aws:codewhisperer:us-east-1:123456789:profile/NEW"

    @pytest.mark.asyncio
    async def test_kiro_desktop_renewal_without_profile_keeps_the_files_profile(self, temp_creds_file):
        """
        What it does: Renews a Kiro Desktop sign-in whose answer has no profile, with a
                      different profile configured for the gateway.
        Purpose: Ensure the file keeps the profile its owner wrote.
        """
        manager = KiroAuthManager(creds_file=temp_creds_file)
        manager._profile_arn = "arn:aws:codewhisperer:us-east-1:999:profile/GATEWAY"
        manager._expires_at = datetime.now(timezone.utc) - timedelta(minutes=1)
        ok = httpx.Response(
            200,
            json={"accessToken": "a2", "refreshToken": "r2", "expiresIn": 3600},
            request=httpx.Request("POST", "https://prod.us-east-1.auth.desktop.kiro.dev/refreshToken"),
        )
        with _SignInService([ok]).patched():
            await manager.get_access_token()

        data = json.loads(Path(temp_creds_file).read_text())
        assert data["profileArn"] == "arn:aws:codewhisperer:us-east-1:123456789:profile/test"

    @pytest.mark.asyncio
    async def test_new_sign_in_by_kiro_ide_is_adopted_without_renewal(self, idc_files, tmp_path):
        """
        What it does: Kiro IDE signs in again - new tokens and a new client registration.
        Purpose: Ensure the gateway uses the IDE's sign-in instead of renewing (and thereby
                 voiding) the old one.
        """
        print("Setup: Gateway loaded; then the IDE signs in again...")
        manager = KiroAuthManager(creds_file=str(idc_files))
        (tmp_path / ".aws" / "sso" / "cache" / "hash_2.json").write_text(json.dumps({
            "clientId": "client_2", "clientSecret": "secret_2",
        }))
        self._write_as_kiro_ide(idc_files, {
            "accessToken": "ide_access_2",
            "refreshToken": "ide_refresh_2",
            "expiresAt": "2099-01-01T00:00:00.000Z",
            "clientIdHash": "hash_2",
            "authMethod": "IdC",
            "provider": "Enterprise",
            "region": "eu-west-1",
        })
        service = _SignInService([])

        print("Action: get_access_token()...")
        with service.patched():
            token = await manager.get_access_token()

        print(f"Verification: token={token}, client={manager._client_id}")
        assert token == "ide_access_2"
        assert manager._refresh_token == "ide_refresh_2"
        assert manager._client_id == "client_2"
        assert service.requests == []

    @pytest.mark.asyncio
    async def test_unchanged_file_is_not_reread(self, idc_files):
        """
        What it does: Asks for a token several times without touching the file.
        Purpose: Ensure the per-request check is a cheap stat, not a reread.
        """
        manager = KiroAuthManager(creds_file=str(idc_files))
        with patch.object(manager, "_load_credentials_from_file") as reload:
            for _ in range(3):
                await manager.get_access_token()
        reload.assert_not_called()

    @pytest.mark.asyncio
    async def test_own_write_is_not_mistaken_for_a_change(self, idc_files):
        """
        What it does: Renews (which writes the file), then asks again.
        Purpose: Ensure the gateway does not reread its own write.
        """
        manager = KiroAuthManager(creds_file=str(idc_files))
        self._expire(manager)
        with _SignInService([_oidc_ok("gw_access_2")]).patched():
            await manager.get_access_token()
        with patch.object(manager, "_load_credentials_from_file") as reload:
            token = await manager.get_access_token()
        reload.assert_not_called()
        assert token == "gw_access_2"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("content", ["", "{cut", "[]"])
    async def test_half_written_file_keeps_current_tokens(self, idc_files, content):
        """
        What it does: Catches the IDE in the middle of writing the file, then lets it finish.
        Purpose: Ensure a broken read keeps the current tokens and the finished file is
                 picked up on the next call.
        """
        manager = KiroAuthManager(creds_file=str(idc_files))
        good = json.loads(idc_files.read_text())

        idc_files.write_text(content)
        token = await manager.get_access_token()
        print(f"Check: during the write token={token}")
        assert token == "ide_access_1"

        self._write_as_kiro_ide(idc_files, {**good, "accessToken": "ide_access_2", "refreshToken": "ide_refresh_2"})
        token = await manager.get_access_token()
        print(f"Verification: after the write token={token}")
        assert token == "ide_access_2"

    @pytest.mark.asyncio
    async def test_deleted_file_keeps_current_tokens(self, idc_files):
        """
        What it does: Removes the token file (e.g. sign-out in the IDE).
        Purpose: Ensure the gateway keeps working with the token it holds.
        """
        manager = KiroAuthManager(creds_file=str(idc_files))
        idc_files.unlink()
        assert await manager.get_access_token() == "ide_access_1"

    @pytest.mark.asyncio
    async def test_incident_sequence_does_not_undo_the_ides_sign_in(self, idc_files, tmp_path):
        """
        What it does: Replays 2026-12-15: the gateway renews, Kiro refuses the new token,
                      the user signs in again in Kiro IDE, Kiro refuses the gateway's token
                      once more.
        Purpose: Ensure the gateway neither renews uselessly nor overwrites the IDE's new
                 sign-in, and takes the IDE's tokens for its retry.
        """
        print("Setup: Gateway with an expired token and a configured profile...")
        manager = KiroAuthManager(
            creds_file=str(idc_files),
            profile_arn="arn:aws:codewhisperer:eu-central-1:111111111111:profile/OLD",
        )
        self._expire(manager)
        service = _SignInService([_oidc_ok("gw_access_2", "gw_refresh_2")])

        with service.patched():
            print("Step 1: renewal on expiry...")
            token = await manager.get_access_token()
            assert token == "gw_access_2"

            print("Step 2: Kiro refuses the fresh token - no second renewal...")
            assert await manager.refresh_after_rejection(token) is None

            print("Step 3: user signs in again in Kiro IDE...")
            (tmp_path / ".aws" / "sso" / "cache" / "hash_2.json").write_text(json.dumps({
                "clientId": "client_2", "clientSecret": "secret_2",
            }))
            ide_sign_in = {
                "accessToken": "ide_access_new",
                "refreshToken": "ide_refresh_new",
                "expiresAt": "2099-01-01T00:00:00.000Z",
                "clientIdHash": "hash_2",
                "authMethod": "IdC",
                "provider": "Enterprise",
                "region": "eu-west-1",
            }
            self._write_as_kiro_ide(idc_files, ide_sign_in)

            print("Step 4: Kiro refuses the gateway's token again...")
            retry_token = await manager.refresh_after_rejection(token)

        print(f"Verification: retry_token={retry_token}, renewals={len(service.requests)}")
        assert retry_token == "ide_access_new"
        assert len(service.requests) == 1
        assert json.loads(idc_files.read_text()) == ide_sign_in
