import ssl
from unittest.mock import Mock, patch

import pytest
import requests

from fintorch.api.binance._future.network.https import BinanceFutureHttps
from fintorch.utils.websocket import Websocket


@pytest.mark.parametrize(
    "method, signed, count",
    [("get", False, 3), ("get", True, 1), ("post", False, 1), ("delete", False, 1)],
)
def test_retry_policy(method, signed, count, monkeypatch):
    client = BinanceFutureHttps(api_key="dummy", secret_key="dummy")
    monkeypatch.setenv("FINTORCH_CONNECT_TIMEOUT", "2")
    monkeypatch.setenv("FINTORCH_READ_TIMEOUT", "8")
    with (
        patch("requests.request", side_effect=requests.Timeout) as request,
        patch("time.sleep"),
    ):
        with pytest.raises(requests.Timeout):
            getattr(client, method)("/test", sign=signed)
        assert request.call_count == count
        assert request.call_args.kwargs["timeout"] == (2, 8)


def test_signed_parameters_unchanged():
    client = BinanceFutureHttps(api_key="dummy", secret_key="dummy")
    params = {"symbol": "TEST"}
    _, prepared, _ = client.prepare("GET", "/test", params, True)
    assert params == {"symbol": "TEST"}
    assert "signature" in prepared


def test_websocket_shutdown():
    with patch("websocket.WebSocket") as factory:
        connection = factory.return_value
        connection.connected = False
        client = Websocket("wss://example.invalid", Mock())
        assert factory.call_args.kwargs["sslopt"] == {
            "cert_reqs": ssl.CERT_REQUIRED,
            "check_hostname": True,
        }
        client.close()
        assert not client._send_thread.is_alive()
        assert not client._recv_thread.is_alive()
        connection.shutdown.assert_called()
        connection.connect.assert_not_called()
