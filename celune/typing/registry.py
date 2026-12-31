# SPDX-License-Identifier: Apache-2.0
"""Typed shared metadata for Celune's model registry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, cast

from .common import JSON, JSONSerializable

ModelCategory = Literal["tts", "llm", "asr", "other"]


@dataclass(frozen=True)
class ModelMetadata:
    """Describe a model artifact and the terms Celune has reviewed.

    ``revision`` is the canonical immutable repository commit or artifact digest.
    ``additional_revisions`` contains other explicitly reviewed commits for
    variants of the same repository. ``None`` for a license or restriction
    flag means Celune does not know that value. Unknown terms require an explicit
    acknowledgement before use.
    """

    model_id: str
    display_name: str
    category: ModelCategory
    revision: str
    license_id: Optional[str]
    license_url: Optional[str]
    non_commercial: Optional[bool]
    research_only: Optional[bool]
    repository_url: str
    roles: tuple[str, ...] = ()
    tier: Optional[Literal["standard", "smart"]] = None
    supports_vision: Optional[bool] = None
    terms_review_required: bool = False
    user_acknowledgement_required: bool = False
    additional_revisions: tuple[str, ...] = ()

    @property
    def pinned_revisions(self) -> tuple[str, ...]:
        """Return the canonical revision and any reviewed variant revisions."""
        return (self.revision, *self.additional_revisions)

    @property
    def requires_consent(self) -> bool:
        """Return whether terms are restricted, incomplete, or unregistered."""
        return (
            self.license_id is None
            or self.license_url is None
            or self.non_commercial is None
            or self.research_only is None
            or self.non_commercial is True
            or self.research_only is True
            or self.terms_review_required
            or self.user_acknowledgement_required
        )

    @property
    def commercial_use_allowed(self) -> bool:
        """Return whether reviewed metadata confirms commercial use is allowed."""
        return (
            self.license_id is not None
            and self.license_url is not None
            and self.non_commercial is False
            and self.research_only is False
            and not self.terms_review_required
        )

    def to_dict(self, *, consented: Optional[bool] = None) -> JSON:
        """Return the public API representation of this model."""
        result: JSON = {
            "model_id": self.model_id,
            "display_name": self.display_name,
            "category": self.category,
            "revision": self.revision,
            "additional_revisions": cast(
                JSONSerializable, list(self.additional_revisions)
            ),
            "license": self.license_id,
            "license_url": self.license_url,
            "non_commercial": self.non_commercial,
            "research_only": self.research_only,
            "commercial_use_allowed": self.commercial_use_allowed,
            "repository_url": self.repository_url,
            "roles": cast(JSONSerializable, list(self.roles)),
            "tier": self.tier,
            "supports_vision": self.supports_vision,
            "terms_review_required": self.terms_review_required,
            "user_acknowledgement_required": self.user_acknowledgement_required,
            "requires_consent": self.requires_consent,
        }
        if consented is not None:
            result["consented"] = consented
        return result
