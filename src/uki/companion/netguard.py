"""LAN-only guard (5.7): the companion talks only to RFC 1918 / link-local / IPv6 ULA peers.

Loopback, CGNAT (100.64/10), public, multicast, broadcast and unspecified addresses are refused; IPv4-mapped IPv6 is
unwrapped first. Subnet broadcast cannot be told apart without the netmask (the shell checks it). Zone ids ('%eth0') and prefixes are refused: the shell passes a bare peer address.
"""

from __future__ import annotations

import ipaddress

_V4_LAN = tuple(ipaddress.ip_network(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "169.254.0.0/16"))
_V6_LAN = tuple(ipaddress.ip_network(n) for n in ("fe80::/10", "fd00::/8"))  # fc00::/8 is unassigned
_V4_RESERVED = tuple(ipaddress.ip_network(n) for n in ("169.254.0.0/24", "169.254.255.0/24", "169.254.169.254/32"))  # RFC 3927; .169.254 metadata


def is_lan_address(text: str) -> bool:
    if not text or "%" in text or "/" in text:
        return False
    try:
        ip = ipaddress.ip_address(text)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if ip.is_loopback or ip.is_multicast or ip.is_unspecified:
        return False
    nets = _V4_LAN if isinstance(ip, ipaddress.IPv4Address) else _V6_LAN
    if isinstance(ip, ipaddress.IPv4Address) and any(ip in n for n in _V4_RESERVED):
        return False
    return any(ip in n for n in nets)
