"""Links to other hosts with the real prober: what goes out, and to which addresses."""

from __future__ import annotations

import contextlib
import socket
import threading
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rashid_core import LiveCoverage, _store, validate_live
from rashid_core.catalog import CatalogGraph
from rashid_core.ids import LIV_LINK_TARGET
from rashid_core.live import _DefaultProber
from rashid_core.report import LinkCoverage
from tests._https import HttpsServer, Route
from tests.conftest import CatalogBuilder

pytestmark = pytest.mark.integration

_PUBLIC = "93.184.216.34"
_PRIVATE = [
    "127.0.0.1",
    "10.1.2.3",
    "192.168.0.1",
    "169.254.169.254",
    "100.64.0.1",
    "0.0.0.0",
    "::1",
    "fd00::1",
    "fe80::1%2",
    "::ffff:10.0.0.1",
    "::ffff:224.0.0.1",
    "224.0.1.1",
]


class _Names:
    """Stands in for DNS, and leads each connection to a public address to the local server."""

    def __init__(self, server: HttpsServer, monkeypatch: pytest.MonkeyPatch) -> None:
        self.port = int(server.base.rpartition(":")[2])
        self.known: dict[str, list[str]] = {}
        self.connected: list[str] = []
        connect = socket.create_connection

        def create(address: tuple[str, int], *args: Any) -> socket.socket:
            if address[1] != 1:  # the port of the publish host, which is down
                self.connected.append(address[0])
            return connect(("127.0.0.1", address[1]), *args)

        monkeypatch.setattr(_store, "_addresses", lambda host, _port: self.known[host])
        monkeypatch.setattr(socket, "create_connection", create)

    def url(self, host: str, path: str) -> str:
        return f"https://{host}:{self.port}/{path}"


@pytest.fixture
def names(https_server: HttpsServer, monkeypatch: pytest.MonkeyPatch) -> _Names:
    _proxy(monkeypatch, None)
    return _Names(https_server, monkeypatch)


def _proxy(monkeypatch: pytest.MonkeyPatch, url: str | None) -> None:
    for name in ("https_proxy", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.delenv(name, raising=False)
    if url is not None:
        monkeypatch.setenv("https_proxy", url)
    _store.reset()  # an opener reads the proxy settings once


def _check(catalog: CatalogBuilder, href: str) -> tuple[list[str], LinkCoverage]:
    catalog.collection("roads", links=[{"rel": "via", "href": href}])
    coverage = LiveCoverage()
    graph = CatalogGraph.load(catalog.write())
    found = validate_live(graph, base_url="https://127.0.0.1:1/c/", coverage=coverage)
    (group,) = coverage.external_links
    return [f.message for f in found if f.rule_id == LIV_LINK_TARGET], group


@pytest.mark.parametrize("address", _PRIVATE)
def test_no_link_leads_to_a_private_network(
    https_server: HttpsServer, names: _Names, catalog: CatalogBuilder, address: str
) -> None:
    """One private address among public ones is enough, and no connection is made."""
    names.known["page.example"] = [_PUBLIC, address]
    found, group = _check(catalog, names.url("page.example", "x"))

    assert (found, group.not_checked) == ([], 1)
    assert (names.connected, https_server.seen) == ([], [])


@pytest.mark.parametrize(("address", "connected"), [("10.0.0.1", []), (_PUBLIC, ["127.0.0.1"])])
def test_a_proxy_gets_no_link_to_a_private_network(
    names: _Names,
    catalog: CatalogBuilder,
    monkeypatch: pytest.MonkeyPatch,
    address: str,
    connected: list[str],
) -> None:
    """The proxy itself can have a private address, and here it is down."""
    _proxy(monkeypatch, "http://127.0.0.1:9")
    names.known["page.example"] = [address]
    _found, group = _check(catalog, names.url("page.example", "x"))

    assert (group.not_checked, group.unreachable) == ((0, 1) if connected else (1, 0))
    assert names.connected == connected


def test_a_proxy_is_sent_to_the_address_that_was_checked(
    https_server: HttpsServer,
    names: _Names,
    catalog: CatalogBuilder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A proxy that resolves the name itself can find another, private address."""
    asked: list[str] = []

    def tunnel(client: socket.socket) -> None:
        request = b""
        while b"\r\n\r\n" not in request and (data := client.recv(4096)):
            request += data
        asked.append(request.split(b" ")[1].decode())
        client.sendall(b"HTTP/1.1 200 OK\r\n\r\n")
        server = socket.socket()
        server.connect(("127.0.0.1", names.port))
        for source, sink in ((client, server), (server, client)):
            threading.Thread(target=_pipe, args=(source, sink), daemon=True).start()

    with socket.create_server(("127.0.0.1", 0)) as proxy:

        def accept() -> None:
            with contextlib.suppress(OSError):  # the test closes the listener
                while True:
                    tunnel(proxy.accept()[0])

        threading.Thread(target=accept, daemon=True).start()
        _proxy(monkeypatch, f"http://127.0.0.1:{proxy.getsockname()[1]}")
        names.known["page.example"] = [_PUBLIC]
        _found, group = _check(catalog, names.url("page.example", "gone"))

    assert group.absent == 1
    assert set(asked) == {f"{_PUBLIC}:{names.port}"}
    assert {s.headers["host"] for s in https_server.seen} == {f"page.example:{names.port}"}


def _pipe(source: socket.socket, sink: socket.socket) -> None:
    with contextlib.suppress(OSError):
        while data := source.recv(4096):
            sink.sendall(data)
        sink.shutdown(socket.SHUT_WR)


def test_no_redirect_of_a_link_leads_to_a_private_network(
    https_server: HttpsServer, names: _Names, catalog: CatalogBuilder
) -> None:
    names.known = {"page.example": [_PUBLIC], "inside.example": ["10.0.0.1"]}
    moved = {"Location": names.url("inside.example", "secret")}
    https_server.routes["/x"] = Route(status=302, headers=moved)

    found, group = _check(catalog, names.url("page.example", "x"))

    assert (found, group.not_checked) == ([], 1)
    assert [s.path for s in https_server.seen] == ["/x"]


def test_a_link_goes_out_as_written_to_the_address_that_was_checked(
    https_server: HttpsServer, names: _Names, catalog: CatalogBuilder
) -> None:
    names.known["page.example"] = [_PUBLIC]
    found, group = _check(catalog, names.url("page.example", "a%2Cb,c%3Ad"))

    assert (len(found), group.absent) == (1, 1)  # the server has no such page
    assert [(s.method, s.path) for s in https_server.seen] == [
        ("HEAD", "/a%2Cb,c%3Ad"),
        ("GET", "/a%2Cb,c%3Ad"),
    ]
    assert set(names.connected) == {_PUBLIC}


def test_the_next_address_is_tried_when_one_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    tried: list[str] = []

    def create(address: tuple[str, int], *_args: Any) -> None:
        tried.append(address[0])
        if address[0] == "2606:2800::1":
            raise OSError("no route to host")

    monkeypatch.setattr(socket, "create_connection", create)
    _store._connect(["2606:2800::1", _PUBLIC], ("page.example", 443), 30)
    assert tried == ["2606:2800::1", _PUBLIC]
    with pytest.raises(OSError, match="no route"):
        _store._connect(["2606:2800::1"], ("page.example", 443), 30)


@given(address=st.ip_addresses(v=4).map(str))
def test_only_a_global_address_is_public(address: str) -> None:
    from ipaddress import ip_address

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_store, "_addresses", lambda _host, _port: [address])
        if ip_address(address).is_private:
            with pytest.raises(_store.PrivateAddressError):
                _store._public_addresses("page.example", 443)
        elif ip_address(address).is_global and not ip_address(address).is_multicast:
            assert _store._public_addresses("page.example", 443) == [address]


def test_the_publish_host_can_be_on_a_private_network(https_server: HttpsServer) -> None:
    """Only the links to other hosts have the restriction: an intranet catalog is checked."""
    https_server.routes["/x"] = Route(body=b"x")
    assert _DefaultProber().request("HEAD", https_server.url("x"), {}).status == 200


def test_a_link_that_redirects_to_itself_is_asked_once(
    https_server: HttpsServer, names: _Names, catalog: CatalogBuilder
) -> None:
    names.known["page.example"] = [_PUBLIC]
    https_server.routes["/x"] = Route(302, headers={"Location": "/x#part"})
    found, group = _check(catalog, names.url("page.example", "x"))

    assert (found, group.other, len(https_server.seen)) == ([], 1, 1)
