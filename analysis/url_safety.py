# analysis/url_safety.py
"""
Shared SSRF guard. Originally lived only in app.py (for downloading a model
.pkl/.h5 from a URL); factored out so xai.py can re-validate a registered
remote-endpoint URL immediately before every inference call too, not just
once at Model Library registration time (DNS can change in between).
"""
import socket
import ipaddress
from urllib.parse import urlparse


def is_safe_url(url: str):
    """Returns (True, None) or (False, reason). Rejects private/loopback addresses."""
    try:
        parsed = urlparse(url)
    except Exception:
        return False, "Malformed URL"

    if parsed.scheme not in ("http", "https"):
        return False, "URL scheme must be http or https"

    hostname = parsed.hostname
    if not hostname:
        return False, "URL has no hostname"

    try:
        ip_str = socket.gethostbyname(hostname)
        addr = ipaddress.ip_address(ip_str)
        if (
            addr.is_private
            or addr.is_loopback
            or addr.is_link_local
            or addr.is_reserved
        ):
            return False, "URL resolves to a restricted internal address"
    except socket.gaierror:
        return False, f"Could not resolve hostname: {hostname}"

    return True, None
