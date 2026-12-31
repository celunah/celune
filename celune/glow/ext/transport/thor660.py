# SPDX-License-Identifier: Apache-2.0
"""Read and validate the Thor 660 live lighting profile over HID features."""

from __future__ import annotations

import os
import time
import secrets
import importlib
import threading
from typing import Union, Optional, Protocol, cast
from collections.abc import Mapping, Callable, Sequence

from ..thor660 import (
    PID,
    VID,
    ACTIVE_BASE,
    BLOCK_COUNT,
    REPORT_BYTES,
    PROFILE_BYTES,
    challenge_value,
    profile_packets,
    profile_checksum,
    validate_profile,
    is_lighting_collection,
)
from ..wear.thor660 import ThorWearLedger, ThorWearStatus

REPORT_ID = 0
HID_REPORT_BYTES = REPORT_BYTES + 1
READ_OPCODE = 0x12
STATUS_OPCODE = 0x02
READ_ACK = bytes((0x04, READ_OPCODE, 0x00, 0x01))
READ_PENDING = bytes((0x04, READ_OPCODE, 0x00, 0x00))
STATUS_ACK = bytes((0x04, STATUS_OPCODE, 0x00, 0x01))
READ_PENDING_LIMIT = 4
FEATURE_REPORT_DELAY_SECONDS = 0.035
PENDING_RETRY_DELAY_SECONDS = 0.1
WRITE_REPORT_DELAY_SECONDS = 0.017
WRITE_ACK = bytes((0x04, 0x13, 0x00, 0x01))
HANDSHAKE_ACK = bytes((0x04, 0xAB, 0x00, 0x01))
HANDSHAKE_STATUS_ACK = bytes((0x04, 0x02, 0x00, 0x01))
FINALIZE_OPCODE = 0xF0


class HidDevice(Protocol):
    """The feature-report methods exposed by hidapi's device handle."""

    def open_path(self, path: Union[bytes, str]) -> None:
        """Open the exact enumerated HID collection."""

    def send_feature_report(self, data: bytes) -> int:
        """Send one complete report, including report ID zero."""

    def get_feature_report(self, report_id: int, max_length: int) -> Sequence[int]:
        """Read one complete feature report, including its report ID."""

    def close(self) -> None:
        """Close this HID handle."""


class HidApi(Protocol):
    """The small hidapi surface needed for exact Thor collection access."""

    def enumerate(
        self, vendor_id: int, product_id: int
    ) -> Sequence[Mapping[str, object]]:
        """Enumerate matching HID collections."""

    def device(self) -> HidDevice:
        """Create a feature-report handle."""


class Thor660Transport:
    """Read and commit verified full Thor profiles over the exact HID path.

    The writer accepts only a structurally valid 1152-byte profile. It uses the
    captured handshake, checks the nonce response and profile checksum, counts
    each attempted flash commit durably, and never retries ambiguous failures.
    """

    def __init__(
        self,
        hid_api: Optional[HidApi] = None,
        sleeper: Callable[[float], None] = time.sleep,
        wear_ledger: Optional[ThorWearLedger] = None,
    ) -> None:
        """Store the optional HID API and an injectable pacing function.

        Args:
            hid_api: Optional hidapi-compatible object, primarily for tests.
            sleeper: Delay function used between feature reports.
            wear_ledger: Optional durable page-wear ledger, injectable for tests.
        """
        self._hid_api = hid_api
        self._sleeper = sleeper
        self._device: Optional[HidDevice] = None
        self._lock = threading.RLock()
        self._wear_ledger = wear_ledger or ThorWearLedger()
        self._known_profile: Optional[bytes] = None
        self.last_error: Optional[str] = None

    @property
    def connected(self) -> bool:
        """Return whether the exact keyboard feature collection is open."""
        return self._device is not None

    @staticmethod
    def _load_hid_api() -> HidApi:
        """Import HID only outside pytest-controlled test processes."""
        if (
            os.environ.get("CELUNE_TEST_HARDWARE_DISABLED") == "1"
            or "PYTEST_CURRENT_TEST" in os.environ
        ):
            raise RuntimeError(
                "Error: real Thor 660 HID access is disabled during tests"
            )
        try:
            module = importlib.import_module("hid")
        except ImportError as error:
            raise RuntimeError(
                "Error: direct HID support requires the glow-hid extra"
            ) from error
        return cast(HidApi, module)

    @staticmethod
    def _read_command(opcode: int, count: int = 0) -> bytes:
        """Build only the captured profile-read and checksum-status requests."""
        if (opcode, count) not in ((READ_OPCODE, BLOCK_COUNT), (STATUS_OPCODE, 0)):
            raise ValueError("Error: unsupported Thor read-only feature command")
        report = bytearray(HID_REPORT_BYTES)
        report[0] = REPORT_ID
        report[1] = 0x04
        report[2] = opcode
        report[9] = count
        return bytes(report)

    @staticmethod
    def _write_command(opcode: int, count: int = 0) -> bytes:
        """Build only commands present in the captured profile transaction."""
        if (opcode, count) not in (
            (0xAB, 0),
            (STATUS_OPCODE, 0),
            (0x13, BLOCK_COUNT),
            (FINALIZE_OPCODE, 0),
        ):
            raise ValueError("Error: unsupported Thor profile-write command")
        report = bytearray(HID_REPORT_BYTES)
        report[0] = REPORT_ID
        report[1] = 0x04
        report[2] = opcode
        report[9] = count
        return bytes(report)

    @staticmethod
    def _is_first_data_page(page: bytes) -> bool:
        """Recognize page zero only when all four mode signatures match."""
        if len(page) != REPORT_BYTES:
            return False
        return all(
            page[offset] == index + 1 and page[offset + 14 : offset + 16] == b"\xaa\x55"
            for index, offset in enumerate(range(0, 64, 16))
        )

    def connect(self) -> bool:
        """Open the unique VID/PID, MI_00, usage 1:6 feature collection."""
        if self._device is not None:
            return True

        try:
            hid_api = self._hid_api or self._load_hid_api()
            matches = [
                record
                for record in hid_api.enumerate(VID, PID)
                if is_lighting_collection(record)
            ]
            if len(matches) != 1:
                self.last_error = (
                    "Expected exactly one Thor 660 MI_00 keyboard collection"
                )
                return False
            path = matches[0].get("path")
            if not isinstance(path, (bytes, str)):
                self.last_error = "Thor 660 HID collection has no usable path"
                return False
            device = hid_api.device()
            device.open_path(path)
        except Exception as error:
            self.last_error = str(error)
            return False

        self._hid_api = hid_api
        self._device = device
        self.last_error = None
        return True

    def disconnect(self) -> None:
        """Close the feature handle and release the device for other clients."""
        device = self._device
        self._device = None
        self._known_profile = None
        if device is not None:
            device.close()

    def _send_feature_report(
        self,
        report: bytes,
        delay_seconds: float = FEATURE_REPORT_DELAY_SECONDS,
    ) -> None:
        """Send an exact 65-byte feature report and reject short transfers."""
        device = self._device
        if device is None:
            raise RuntimeError("Error: Thor 660 feature handle is not open")
        if len(report) != HID_REPORT_BYTES or report[0] != REPORT_ID:
            raise ValueError("Error: invalid Thor 660 outbound report")
        written = device.send_feature_report(report)
        if written != HID_REPORT_BYTES:
            raise RuntimeError(f"Error: short Thor 660 feature write ({written})")
        self._sleeper(delay_seconds)

    def _get_feature_payload(
        self,
        delay_seconds: float = FEATURE_REPORT_DELAY_SECONDS,
    ) -> bytes:
        """Read exactly 64 payload bytes from report ID zero."""
        device = self._device
        if device is None:
            raise RuntimeError("Error: Thor 660 feature handle is not open")
        report = bytes(device.get_feature_report(REPORT_ID, HID_REPORT_BYTES))
        if len(report) != HID_REPORT_BYTES or report[0] != REPORT_ID:
            raise RuntimeError(
                "Error: invalid Thor 660 feature report size or report ID"
            )
        self._sleeper(delay_seconds)
        return report[1:]

    def _read_first_page_or_ack(self) -> tuple[bytes, ...]:
        """Resolve the verified ACK-first and data-first firmware variants."""
        first = self._get_feature_payload()
        for _ in range(READ_PENDING_LIMIT):
            if first[:4] != READ_PENDING:
                break
            self._sleeper(PENDING_RETRY_DELAY_SECONDS)
            first = self._get_feature_payload()

        if first[:4] == READ_ACK:
            if first[8] != BLOCK_COUNT:
                raise RuntimeError(
                    "Error: Thor 660 read ACK has an invalid block count"
                )
            return ()
        if self._is_first_data_page(first):
            return (first,)
        raise RuntimeError("Error: Thor 660 returned neither a valid ACK nor page zero")

    def _read_profile_locked(self) -> bytes:
        """Read and validate the current profile while holding the transport lock."""
        self._send_feature_report(self._read_command(READ_OPCODE, BLOCK_COUNT))
        blocks = list(self._read_first_page_or_ack())
        blocks.extend(
            self._get_feature_payload() for _ in range(BLOCK_COUNT - len(blocks))
        )
        profile = b"".join(blocks)
        if len(profile) != PROFILE_BYTES:
            raise RuntimeError("Error: incomplete Thor 660 profile read")

        self._send_feature_report(self._read_command(STATUS_OPCODE))
        status = self._get_feature_payload()
        if status[:4] != STATUS_ACK:
            raise RuntimeError("Error: invalid Thor 660 checksum status response")

        expected_checksum = int.from_bytes(status[4:8], "little")
        validate_profile(profile)
        actual_checksum = profile_checksum(profile)
        if expected_checksum != actual_checksum:
            raise RuntimeError(
                "Error: Thor 660 profile checksum does not match live status"
            )
        self._known_profile = profile
        return profile

    def read_profile(self) -> bytes:
        """Read the complete current profile and verify its device checksum.

        Returns:
            bytes: The validated, current 1152-byte lighting profile.

        Raises:
            RuntimeError: If the HID transfer, response variant, or checksum fails.
            ValueError: If the device profile has an unknown structure.
        """
        with self._lock:
            if self._device is None:
                raise RuntimeError("Error: Thor 660 feature handle is not open")
            return self._read_profile_locked()

    @property
    def wear_status(self) -> ThorWearStatus:
        """Return the durable count of attempted worst-page program operations."""
        return self._wear_ledger.status()

    def write_profile(self, profile: bytes) -> None:
        """Commit one validated profile using the captured flash protocol.

        A successful write proves every captured acknowledgement and the
        device-reported additive checksum. Callers must perform a full live
        readback before the session is released. Ambiguous failures are never
        retried automatically, and the wear ledger is charged before 04 13.

        Args:
            profile: Complete 1152-byte target profile derived from live state.

        Raises:
            RuntimeError: If a response, checksum, ledger, or HID transfer fails.
            ValueError: If the profile does not match the observed v1.03 layout.
        """
        validate_profile(profile)
        pages = profile_packets(profile)
        with self._lock:
            if self._device is None:
                raise RuntimeError("Error: Thor 660 feature handle is not open")
            previous = self._known_profile
            if previous is None:
                raise RuntimeError(
                    "Error: Thor 660 requires a successful live read before writing"
                )
            if (
                previous[ACTIVE_BASE] != 1
                or previous[ACTIVE_BASE : ACTIVE_BASE + 16] != previous[:16]
            ):
                raise RuntimeError(
                    "Error: Thor 660 updates require the verified static active mode"
                )
            allowed_offsets = set(range(1, 4)) | set(
                range(ACTIVE_BASE, ACTIVE_BASE + 16)
            )
            if any(
                before != after and offset not in allowed_offsets
                for offset, (before, after) in enumerate(zip(previous, profile))
            ):
                raise ValueError(
                    "Error: Thor 660 static updates must preserve other bytes"
                )
            if profile[ACTIVE_BASE : ACTIVE_BASE + 16] != profile[:16]:
                raise ValueError("Error: Thor 660 active record must match static mode")
            if profile == previous:
                return

            delay = WRITE_REPORT_DELAY_SECONDS
            self._send_feature_report(self._write_command(0xAB), delay)
            handshake = self._get_feature_payload(delay)
            if handshake[:4] != HANDSHAKE_ACK:
                raise RuntimeError("Error: invalid Thor 660 write handshake ACK")

            nonce = secrets.token_bytes(REPORT_BYTES)
            nonce_report = bytes((REPORT_ID,)) + nonce
            self._send_feature_report(nonce_report, delay)
            self._send_feature_report(self._write_command(STATUS_OPCODE), delay)
            challenge = self._get_feature_payload(delay)
            if challenge[:4] != HANDSHAKE_STATUS_ACK or int.from_bytes(
                challenge[4:8], "little"
            ) != challenge_value(nonce):
                raise RuntimeError("Error: Thor 660 write challenge did not validate")

            self._wear_ledger.record_attempt()
            self._send_feature_report(self._write_command(0x13, BLOCK_COUNT), delay)
            write_ack = self._get_feature_payload(delay)
            if write_ack[:4] != WRITE_ACK or write_ack[8] != BLOCK_COUNT:
                raise RuntimeError("Error: invalid Thor 660 profile-write ACK")

            for page in pages:
                self._send_feature_report(bytes((REPORT_ID,)) + page, delay)

            self._send_feature_report(self._write_command(STATUS_OPCODE), delay)
            checksum_status = self._get_feature_payload(delay)
            if checksum_status[:4] != HANDSHAKE_STATUS_ACK:
                raise RuntimeError("Error: invalid Thor 660 write checksum response")
            expected_checksum = int.from_bytes(checksum_status[4:8], "little")
            if expected_checksum != profile_checksum(profile):
                raise RuntimeError("Error: Thor 660 write checksum does not match")

            self._send_feature_report(self._write_command(FINALIZE_OPCODE), delay)
            self._known_profile = profile
            self.last_error = None
