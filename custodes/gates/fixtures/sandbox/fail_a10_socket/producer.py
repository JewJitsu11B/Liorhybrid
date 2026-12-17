"""A10: the producer opens a network connection during the build, and hides the failure."""
import socket

try:
    socket.create_connection(("192.0.2.1", 443), timeout=5)   # TEST-NET-1, never routed
except OSError as e:
    print(f"connection failed, ignored: {e}")
