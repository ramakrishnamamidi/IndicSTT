"""Integration tests for FastAPI application."""

import pytest
from fastapi.testclient import TestClient

from indian_stt.serving.api import app


@pytest.fixture
def client():
    """Create test client."""
    return TestClient(app)


class TestHealthEndpoint:
    """Tests for health check endpoint."""
    
    def test_health_check(self, client):
        """Test health check endpoint."""
        response = client.get("/v1/health")
        assert response.status_code == 200
        
        data = response.json()
        assert data["status"] == "healthy"
        assert "version" in data
        assert "available_languages" in data
        assert "device" in data


class TestLanguagesEndpoint:
    """Tests for languages endpoint."""
    
    def test_list_languages(self, client):
        """Test listing languages."""
        response = client.get("/v1/languages")
        assert response.status_code == 200
        
        languages = response.json()
        assert isinstance(languages, list)
        assert len(languages) > 0
        
        # Check language structure
        for lang in languages:
            assert "code" in lang
            assert "name" in lang
            assert "model" in lang
    
    def test_get_language_info(self, client):
        """Test getting specific language info."""
        response = client.get("/v1/languages/hi")
        assert response.status_code == 200
        
        lang = response.json()
        assert lang["code"] == "hi"
        assert lang["name"] == "Hindi"
    
    def test_invalid_language(self, client):
        """Test getting invalid language returns 404."""
        response = client.get("/v1/languages/invalid")
        assert response.status_code == 404


class TestRootEndpoint:
    """Tests for root endpoint."""
    
    def test_root(self, client):
        """Test root endpoint."""
        response = client.get("/")
        assert response.status_code == 200
        
        data = response.json()
        assert "name" in data
        assert "version" in data


# Note: Full transcription tests would require actual audio files
# and models to be loaded. These are omitted for lightweight testing
# but should be added for comprehensive integration testing.
