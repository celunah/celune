# SPDX-License-Identifier: Apache-2.0
"""Registry of repository-bundled default voice packs."""

from typing import Final
from types import MappingProxyType
from collections.abc import Mapping

DEFAULT_CEVOICE_PACK_SHA256: Final[str] = (
    "772203fb40e2a688a6ca75b1fdf31819ceea370e61f591c3a5c3aa953fe51da2"
)
PREVIOUS_DEFAULT_CEVOICE_PACK_SHA256: Final[str] = (
    "e2e5cb2b6ec32dcc3b1d375657b24b1a094574b109296ed575dc0ed47c55e7ed"
)
LEGACY_DEFAULT_CEVOICE_PACK_SHA256: Final[str] = (
    "6aa4f7928e9333c89f9836635beae159b53a861bcb207f9e5a34b81ed717426a"
)
EARLIER_DEFAULT_CEVOICE_PACK_SHA256: Final[str] = (
    "8422d3f0a455fd5fd89bc4a687a8fb9e7a56a1746d89e4fe3404e29a7004bc5e"
)
OLDEST_DEFAULT_CEVOICE_PACK_SHA256: Final[str] = (
    "35db55adca450062806e20d6c8ae1fc0c0ad5de569cb422321981de80e567851"
)
CLASSIC_CEVOICE_PACK_SHA256: Final[str] = (
    "646d68a70d4402cc5a9f8fdc96c171607d896dfe5424b27748193e3504530023"
)
NATURAL_CEVOICE_PACK_SHA256: Final[str] = (
    "248cdf3d86a6f814dee1486408d70eef134688f0bc5cd30fe96df977b291b81b"
)
OFFICIAL_CEVOICE_PACK_DESIGNATIONS: Final[Mapping[str, str]] = MappingProxyType(
    {
        DEFAULT_CEVOICE_PACK_SHA256: "POC-2",
        PREVIOUS_DEFAULT_CEVOICE_PACK_SHA256: "POC-1.5",
        LEGACY_DEFAULT_CEVOICE_PACK_SHA256: "POC-1.5",
        EARLIER_DEFAULT_CEVOICE_PACK_SHA256: "POC-1.5",
        OLDEST_DEFAULT_CEVOICE_PACK_SHA256: "POC-1.5",
        NATURAL_CEVOICE_PACK_SHA256: "POC-1.5 beta",
        CLASSIC_CEVOICE_PACK_SHA256: "POC-1",
    }
)
KNOWN_DEFAULT_CEVOICE_PACKS: Final[Mapping[str, frozenset[str]]] = MappingProxyType(
    {
        "poc1.cevoice": frozenset({CLASSIC_CEVOICE_PACK_SHA256}),
        "poc15.cevoice": frozenset(
            {
                PREVIOUS_DEFAULT_CEVOICE_PACK_SHA256,
                LEGACY_DEFAULT_CEVOICE_PACK_SHA256,
                EARLIER_DEFAULT_CEVOICE_PACK_SHA256,
                OLDEST_DEFAULT_CEVOICE_PACK_SHA256,
            }
        ),
        "poc15beta.cevoice": frozenset({NATURAL_CEVOICE_PACK_SHA256}),
        "poc2.cevoice": frozenset({DEFAULT_CEVOICE_PACK_SHA256}),
    }
)
OFFICIAL_CEVOICE_PACK_SHA256S: Final[frozenset[str]] = frozenset(
    checksum
    for checksums in KNOWN_DEFAULT_CEVOICE_PACKS.values()
    for checksum in checksums
)
