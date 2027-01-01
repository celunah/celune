# SPDX-License-Identifier: Apache-2.0
"""Operation and backend-mode type aliases."""

from enum import Enum
from typing import Literal

type BackendMode = Literal["normal", "ui_test", "agent_test", "one_shot"]
type OperationMode = Literal["performance", "converse", "agent"]
type UIWorkspace = Literal["speech", "audition"]
type LifecycleAction = Literal["shutdown", "restart"]

OPERATION_MODES: tuple[OperationMode, ...] = ("performance", "converse", "agent")


class OperationState(str, Enum):
    """Low-level engine state independent of ordinary runtime activity."""

    NORMAL = "normal"
    DEGRADED = "degraded"
    STOPPED = "stopped"
    SEMI_FATAL = "semi_fatal"
    FATAL = "fatal"
