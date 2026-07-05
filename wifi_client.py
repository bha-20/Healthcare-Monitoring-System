"""ESP32 WiFi client with HTTP/TCP support."""

from __future__ import annotations

import socket
from dataclasses import dataclass
from typing import Optional, Tuple

import requests


@dataclass
class SendResult:
    ok: bool
    message: str
    response_text: str = ""


class ESP32Client:
    def __init__(self):
        self.host: str = ""
        self.port: int = 80
        self.protocol: str = "auto"  # auto | http | tcp
        self.connected: bool = False
        self._socket: Optional[socket.socket] = None
        self.active_protocol: Optional[str] = None

    @staticmethod
    def _probe_tcp(host: str, port: int, timeout: float = 2.0) -> Tuple[bool, str]:
        try:
            sock = socket.create_connection((host, port), timeout=timeout)
            sock.close()
            return True, f"Reachable at {host}:{port}"
        except OSError as e:
            return False, str(e)

    def configure(self, host: str, port: int = 80, protocol: str = "auto"):
        self.host = host.strip()
        self.port = int(port)
        self.protocol = protocol.lower().strip()

    def connect(self) -> Tuple[bool, str]:
        if not self.host:
            return False, "ESP32 IP is empty"

        if self.protocol in ("http", "auto"):
            ok, msg = self._probe_tcp(self.host, self.port)
            if ok:
                self.connected = True
                self.active_protocol = "http"
                return True, f"Connected (HTTP): {msg}"
            if self.protocol == "http":
                return False, f"HTTP connection failed: {msg}"

        if self.protocol in ("tcp", "auto"):
            try:
                self._socket = socket.create_connection((self.host, self.port), timeout=3)
                self._socket.settimeout(3)
                self.connected = True
                self.active_protocol = "tcp"
                return True, f"Connected (TCP) to {self.host}:{self.port}"
            except OSError as e:
                self.connected = False
                self.active_protocol = None
                return False, f"TCP connection failed: {e}"

        return False, "Unsupported protocol. Use auto/http/tcp."

    def disconnect(self) -> Tuple[bool, str]:
        if self._socket:
            try:
                self._socket.close()
            except OSError:
                pass
        self._socket = None
        self.connected = False
        self.active_protocol = None
        return True, "Disconnected"

    def send_command(self, command: str) -> SendResult:
        if not self.connected or not self.active_protocol:
            return SendResult(False, "Not connected to ESP32")

        command = command.strip()
        if not command:
            return SendResult(False, "Command is empty")

        if self.active_protocol == "http":
            return self._send_http(command)
        if self.active_protocol == "tcp":
            return self._send_tcp(command)

        return SendResult(False, "No active protocol")

    def _send_http(self, command: str) -> SendResult:
        base = f"http://{self.host}:{self.port}"
        try:
            resp = requests.post(f"{base}/command", json={"command": command}, timeout=3)
            if resp.ok:
                return SendResult(True, f"HTTP command sent: {command}", resp.text[:300])

            # Fallback: GET with query in case firmware uses simpler route
            resp2 = requests.get(f"{base}/command", params={"cmd": command}, timeout=3)
            if resp2.ok:
                return SendResult(True, f"HTTP GET fallback sent: {command}", resp2.text[:300])

            return SendResult(False, f"HTTP error: {resp.status_code}", resp.text[:300])
        except requests.RequestException as e:
            return SendResult(False, f"HTTP send failed: {e}")

    def _send_tcp(self, command: str) -> SendResult:
        if not self._socket:
            return SendResult(False, "TCP socket not connected")

        try:
            self._socket.sendall((command + "\n").encode("utf-8"))
            try:
                ack = self._socket.recv(1024).decode("utf-8", errors="ignore").strip()
            except socket.timeout:
                ack = ""
            return SendResult(True, f"TCP command sent: {command}", ack)
        except OSError as e:
            self.connected = False
            self.active_protocol = None
            return SendResult(False, f"TCP send failed: {e}")
