import socket
import pytest


@pytest.fixture(autouse=True)
def _stub_public_dns(monkeypatch):
    """Stub DNS for synthetic public test hostnames so fail-closed SSRF tests work offline."""
    real_getaddrinfo = socket.getaddrinfo
    synthetic_public = {
        "example.com",
        "external-untrusted-api.com",
        "example.org",
        "api.openai.com",
        "api.deepseek.com",
        "api.groq.com",
        "openrouter.ai",
        "api.together.xyz",
        "api.mistral.ai",
        "generativelanguage.googleapis.com",
    }

    def _fake_getaddrinfo(host, port, *args, **kwargs):
        h = (host or "").lower()
        if h in synthetic_public or h.endswith((".example.com", ".example.org", ".example")):
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", int(port or 443)))]
        return real_getaddrinfo(host, port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo)
