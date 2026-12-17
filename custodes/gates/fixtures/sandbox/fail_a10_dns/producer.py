"""A10 by name resolution: the producer looks up a host, and hides the failure."""
import socket

try:
    socket.getaddrinfo("example.invalid", 443)
except OSError as e:
    print(f"lookup failed, ignored: {e}")
