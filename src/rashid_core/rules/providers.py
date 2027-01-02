"""Provider rules (spec: core.md, Providers)."""

from __future__ import annotations

import re
from collections.abc import Iterable

from rashid_core._stac import providers_of, roles_of
from rashid_core.catalog import CatalogGraph, Node
from rashid_core.model import Finding, Severity, json_pointer
from rashid_core.rule import Rule


class ProducerPresentRule(Rule):
    """At least one provider carries the producer role."""

    id = "PTL-PRV-001"
    spec_ids = ("PORTO-CORE-046", "PORTO-CORE-047")
    default_severity = Severity.ERROR
    description = "every collection needs at least one provider with the producer role"
    kinds = ("collection",)

    def check(self, node: Node, graph: CatalogGraph) -> Iterable[Finding]:
        providers = providers_of(node)
        if not providers:
            yield self.finding(
                node,
                "collection declares no providers",
                json_pointer=json_pointer("providers"),
                fix_hint='add a providers array, e.g. [{"name": "Statistics Agency", "roles":'
                ' ["producer", "host"], "url": "https://example.org"}]',
            )
            return
        if not any("producer" in roles_of(p) for p in providers):
            yield self.finding(
                node,
                "no provider carries the 'producer' role",
                json_pointer=json_pointer("providers"),
                fix_hint='add "producer" to the roles of the organization that made the data,'
                " or add that organization as a new provider",
            )


class SingleHostRule(Rule):
    """Exactly one host provider, listed last."""

    id = "PTL-PRV-002"
    spec_ids = ("PORTO-CORE-047",)
    default_severity = Severity.ERROR
    description = "exactly one provider with the host role, listed as the last element"
    kinds = ("collection",)

    def check(self, node: Node, graph: CatalogGraph) -> Iterable[Finding]:
        providers = providers_of(node)
        if not providers:
            return  # PTL-PRV-001 reports the absence
        hosts = [p for p in providers if "host" in roles_of(p)]
        if len(hosts) != 1:
            yield self.finding(
                node,
                f"expected exactly one provider with the 'host' role, found {len(hosts)}",
                json_pointer=json_pointer("providers"),
                fix_hint='leave the "host" role on exactly one provider, the organization'
                " serving these files, and drop it from the rest",
                expected=1,
                actual=len(hosts),
            )
            return
        if "host" not in roles_of(providers[-1]):
            yield self.finding(
                node,
                "the host provider must be the last element of the providers list",
                json_pointer=json_pointer("providers"),
                fix_hint="move the host provider to the end of the providers array",
            )


class HostContactRule(Rule):
    """The host provider is reachable through a url or an email."""

    id = "PTL-PRV-003"
    spec_ids = ("PORTO-CORE-051",)
    default_severity = Severity.ERROR
    description = "the host provider must include a url or an email"
    kinds = ("collection",)

    def check(self, node: Node, graph: CatalogGraph) -> Iterable[Finding]:
        hosts = [p for p in providers_of(node) if "host" in roles_of(p)]
        if len(hosts) != 1:
            return  # PTL-PRV-002 reports host-count problems
        host = hosts[0]
        url = host.get("url")
        email = host.get("email")
        has_url = isinstance(url, str) and url.strip()
        has_email = isinstance(email, str) and email.strip()
        if not has_url and not has_email:
            yield self.finding(
                node,
                f"host provider '{host.get('name', '?')}' has neither a url nor an email",
                json_pointer=json_pointer("providers"),
                fix_hint="add a url to a maintainer contact page, or an email field",
            )


#: The address of a ``Name <url>`` text. A lone bracket, as in ``USDA > NRCS``, is part of a name.
_BRACKETED = re.compile(r"<[^<>]+>")


class ProviderTextRule(Rule):
    """A provider's name, url, and email hold no text in angle brackets.

    It marks a ``Name <url>`` list read as one name. A description is CommonMark, so exempt.
    """

    id = "PTL-PRV-004"
    spec_ids = ("PORTO-CORE-046",)
    default_severity = Severity.WARNING
    description = "a provider's name, url, and email should hold no text in angle brackets"
    kinds = ("collection",)

    def check(self, node: Node, graph: CatalogGraph) -> Iterable[Finding]:
        providers = node.data.get("providers")
        for index, provider in enumerate(providers if isinstance(providers, list) else ()):
            if not isinstance(provider, dict):
                continue
            for field in ("name", "url", "email"):
                value = provider.get(field)
                if isinstance(value, str) and _BRACKETED.search(value):
                    yield self.finding(
                        node,
                        f"the {field} of provider {index + 1} holds text in angle brackets, as"
                        " when 'Name <url>' is stored without being split",
                        json_pointer=json_pointer("providers", index, field),
                        fix_hint="give each organization its own provider, with its name in"
                        " 'name' and its address in 'url' or 'email'",
                    )
