# SPDX-License-Identifier: Apache-2.0
"""Verify live Thor profile reads fail closed without writing flash."""

from __future__ import annotations

from pathlib import Path
from unittest import mock
from collections.abc import Sequence

import pytest

from celune.glow.ext.thor660 import (
    KEY_BASE,
    ACTIVE_BASE,
    BLOCK_COUNT,
    REPORT_BYTES,
    PROFILE_BYTES,
    Thor660Driver,
    challenge_value,
    profile_checksum,
    encode_static_profile,
)
from celune.glow.ext.wear.thor660 import ThorWearLedger
from celune.glow.ext.transport.thor660 import (
    READ_ACK,
    WRITE_ACK,
    STATUS_ACK,
    READ_OPCODE,
    HANDSHAKE_ACK,
    STATUS_OPCODE,
    FINALIZE_OPCODE,
    HID_REPORT_BYTES,
    HANDSHAKE_STATUS_ACK,
    Thor660Transport,
)


def valid_profile() -> bytes:
    """Build a profile with all observed mode and key markers."""
    profile = bytearray(PROFILE_BYTES)
    for offset in range(0, 5 * REPORT_BYTES, 16):
        profile[offset] = offset // 16 + 1 if offset < 304 else 0x80
        profile[offset + 14 : offset + 16] = b"\xaa\x55"
    for offset in range(KEY_BASE, ACTIVE_BASE, 4):
        profile[offset] = 0x80
    profile[ACTIVE_BASE : ACTIVE_BASE + 16] = profile[:16]
    return bytes(profile)


def feature_response(payload: bytes) -> bytes:
    """Add report ID zero to a feature payload."""
    assert len(payload) == REPORT_BYTES
    return b"\x00" + payload


def read_ack() -> bytes:
    """Build the verified ACK-first read response with block count 18."""
    payload = bytearray(REPORT_BYTES)
    payload[:4] = READ_ACK
    payload[8] = BLOCK_COUNT
    return bytes(payload)


def status_response(checksum: int) -> bytes:
    """Build the verified status response and little-endian checksum."""
    payload = bytearray(REPORT_BYTES)
    payload[:4] = STATUS_ACK
    payload[4:8] = checksum.to_bytes(4, "little")
    return bytes(payload)


def challenge_response(nonce: bytes) -> bytes:
    """Build the captured write-handshake challenge response."""
    payload = bytearray(REPORT_BYTES)
    payload[:4] = HANDSHAKE_STATUS_ACK
    payload[4:8] = challenge_value(nonce).to_bytes(4, "little")
    return bytes(payload)


def write_ack() -> bytes:
    """Build the captured profile-write ACK with its 18-page count."""
    payload = bytearray(REPORT_BYTES)
    payload[:4] = WRITE_ACK
    payload[8] = BLOCK_COUNT
    return bytes(payload)


class FakeHidDevice:
    """Capture feature writes and return a deterministic read sequence."""

    def __init__(self, responses: Sequence[bytes]) -> None:
        """Store deterministic response bytes for feature reads."""
        self.responses = list(responses)
        self.writes: list[bytes] = []
        self.opened_path: bytes | str | None = None
        self.closed = False

    def open_path(self, path: bytes | str) -> None:
        """Record the exact HID path selected by the transport."""
        self.opened_path = path

    def send_feature_report(self, data: bytes) -> int:
        """Capture one outbound report and report its full length."""
        self.writes.append(data)
        return len(data)

    def get_feature_report(self, report_id: int, max_length: int) -> Sequence[int]:
        """Return the next captured payload after checking request bounds."""
        assert report_id == 0
        assert max_length == HID_REPORT_BYTES
        return self.responses.pop(0)

    def close(self) -> None:
        """Mark the fake handle closed."""
        self.closed = True


class FakeHidApi:
    """Expose one exact Thor feature collection and its fake handle."""

    def __init__(self, device: FakeHidDevice) -> None:
        """Expose one fake device and its exact collection metadata."""
        self.device_handle = device
        self.records: list[dict[str, object]] = [
            {
                "vendor_id": 0x331A,
                "product_id": 0x5006,
                "interface_number": 0,
                "path": b"usb#vid_331a&pid_5006&mi_00",
                "usage_page": 1,
                "usage": 6,
            }
        ]
        self.enumeration: tuple[int, int] | None = None

    def enumerate(self, vendor_id: int, product_id: int) -> list[dict[str, object]]:
        """Record the VID/PID filter and return the configured collection."""
        self.enumeration = (vendor_id, product_id)
        return self.records

    def device(self) -> FakeHidDevice:
        """Return the configured fake handle."""
        return self.device_handle


def profile_read_responses(profile: bytes) -> list[bytes]:
    """Build an ACK-first complete read and checksum response."""
    return [
        feature_response(read_ack()),
        *(
            feature_response(profile[offset : offset + REPORT_BYTES])
            for offset in range(0, len(profile), REPORT_BYTES)
        ),
        feature_response(status_response(profile_checksum(profile))),
    ]


def make_transport(
    profile: bytes,
    initial_payload: bytes,
) -> tuple[Thor660Transport, FakeHidDevice]:
    """Build a transport fixture for one response-order variant."""
    pages = [
        profile[offset : offset + REPORT_BYTES]
        for offset in range(0, len(profile), REPORT_BYTES)
    ]
    responses = [feature_response(initial_payload)]
    if initial_payload[:4] == READ_ACK:
        responses.extend(feature_response(page) for page in pages)
    elif initial_payload[:4] == bytes((4, READ_OPCODE, 0, 0)):
        responses.extend(
            (
                feature_response(read_ack()),
                *(feature_response(page) for page in pages),
            )
        )
    else:
        responses.extend(feature_response(page) for page in pages[1:])
    responses.append(feature_response(status_response(profile_checksum(profile))))
    device = FakeHidDevice(responses)
    return Thor660Transport(FakeHidApi(device), sleeper=lambda _delay: None), device


class TestThor660Readback:
    """Verify both observed read response orders and fail-closed checks."""

    @pytest.mark.parametrize(
        "guard_name",
        ("CELUNE_TEST_HARDWARE_DISABLED", "PYTEST_CURRENT_TEST"),
    )
    def test_default_transport_blocks_real_hid_in_test_processes(
        self,
        monkeypatch: pytest.MonkeyPatch,
        guard_name: str,
    ) -> None:
        """Block implicit HID import before enumeration or device access."""
        monkeypatch.delenv("CELUNE_TEST_HARDWARE_DISABLED", raising=False)
        monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
        monkeypatch.setenv(guard_name, "1")
        transport = Thor660Transport(sleeper=lambda _delay: None)
        with mock.patch(
            "celune.glow.ext.transport.thor660.importlib.import_module"
        ) as import_module:
            assert not transport.connect()
        assert transport.last_error is not None
        assert "disabled during tests" in transport.last_error
        import_module.assert_not_called()

    def test_ack_then_all_profile_pages_is_verified(self) -> None:
        """Verify ACK-first reads collect and validate all eighteen pages."""
        profile = valid_profile()
        transport, device = make_transport(profile, read_ack())
        assert transport.connect()
        assert transport.read_profile() == profile
        assert device.writes[0][1:3] == bytes((0x04, READ_OPCODE))
        assert device.writes[0][9] == BLOCK_COUNT
        assert device.writes[-1][1:3] == bytes((0x04, STATUS_OPCODE))
        assert [report[2] for report in device.writes] == [
            READ_OPCODE,
            STATUS_OPCODE,
        ]
        assert all(len(report) == HID_REPORT_BYTES for report in device.writes)
        transport.disconnect()
        assert device.closed

    def test_data_first_page_is_included_without_skipping_or_duplicating(self) -> None:
        """Preserve page zero when firmware returns it instead of an ACK."""
        profile = valid_profile()
        first_page = profile[:REPORT_BYTES]
        transport, device = make_transport(profile, first_page)
        assert transport.connect()
        assert transport.read_profile() == profile
        assert len(device.responses) == 0
        transport.disconnect()

    def test_pending_response_is_bounded_before_ack_variant(self) -> None:
        """Accept a pending response only after bounded ACK polling."""
        profile = valid_profile()
        transport, device = make_transport(
            profile, bytes((4, READ_OPCODE, 0, 0)) + bytes(60)
        )
        assert transport.connect()
        assert transport.read_profile() == profile
        assert not device.responses
        transport.disconnect()

    def test_checksum_mismatch_rejects_profile(self) -> None:
        """Reject live profile bytes that disagree with device checksum."""
        profile = valid_profile()
        responses = [
            feature_response(read_ack()),
            *(
                feature_response(profile[offset : offset + REPORT_BYTES])
                for offset in range(0, len(profile), REPORT_BYTES)
            ),
            feature_response(
                status_response((profile_checksum(profile) + 1) & 0xFFFFFFFF)
            ),
        ]
        device = FakeHidDevice(responses)
        transport = Thor660Transport(FakeHidApi(device), sleeper=lambda _delay: None)
        assert transport.connect()
        with pytest.raises(RuntimeError, match="checksum"):
            transport.read_profile()
        assert [report[1:3] for report in device.writes] == [
            bytes((0x04, READ_OPCODE)),
            bytes((0x04, STATUS_OPCODE)),
        ]
        transport.disconnect()

    def test_captured_write_sequence_checks_ack_checksum_and_full_readback(
        self, tmp_path: Path
    ) -> None:
        """Match the captured write transaction and verify full readback."""
        profile = valid_profile()
        candidate = encode_static_profile(profile, (1, 2, 3))
        nonce = bytes(range(REPORT_BYTES))
        responses = [
            *profile_read_responses(profile),
            feature_response(HANDSHAKE_ACK + bytes(REPORT_BYTES - len(HANDSHAKE_ACK))),
            feature_response(challenge_response(nonce)),
            feature_response(write_ack()),
            feature_response(status_response(profile_checksum(candidate))),
            *profile_read_responses(candidate),
        ]
        device = FakeHidDevice(responses)
        ledger = ThorWearLedger(tmp_path / "wear.json")
        transport = Thor660Transport(
            FakeHidApi(device), sleeper=lambda _delay: None, wear_ledger=ledger
        )
        assert transport.connect()
        assert transport.read_profile() == profile
        with mock.patch(
            "celune.glow.ext.transport.thor660.secrets.token_bytes",
            return_value=nonce,
        ):
            transport.write_profile(candidate)
        assert transport.read_profile() == candidate
        assert device.writes[3] == bytes((0,)) + nonce
        assert device.writes[5][1:3] == bytes((0x04, 0x13))
        assert [report[1:] for report in device.writes[6:24]] == [
            candidate[offset : offset + REPORT_BYTES]
            for offset in range(0, len(candidate), REPORT_BYTES)
        ]
        assert device.writes[25][1:3] == bytes((0x04, FINALIZE_OPCODE))
        assert not any(
            report[1:3] in {bytes((0x04, 0x18)), bytes((0x04, 0x19))}
            for report in device.writes
        )
        assert all(len(report) == HID_REPORT_BYTES for report in device.writes)
        assert ledger.status().worst_page_program_operations == 2
        transport.disconnect()
        assert device.closed

    def test_ambiguous_write_failure_is_charged_and_not_retried(
        self, tmp_path: Path
    ) -> None:
        """Charge an ambiguous commit and never replay it automatically."""
        profile = valid_profile()
        candidate = encode_static_profile(profile, (1, 2, 3))
        nonce = bytes(range(REPORT_BYTES))
        invalid_ack = bytes(REPORT_BYTES)
        device = FakeHidDevice(
            [
                *profile_read_responses(profile),
                feature_response(
                    HANDSHAKE_ACK + bytes(REPORT_BYTES - len(HANDSHAKE_ACK))
                ),
                feature_response(challenge_response(nonce)),
                feature_response(invalid_ack),
            ]
        )
        ledger = ThorWearLedger(tmp_path / "wear.json")
        transport = Thor660Transport(
            FakeHidApi(device), sleeper=lambda _delay: None, wear_ledger=ledger
        )
        assert transport.connect()
        assert transport.read_profile() == profile
        with (
            mock.patch(
                "celune.glow.ext.transport.thor660.secrets.token_bytes",
                return_value=nonce,
            ),
            pytest.raises(RuntimeError, match="profile-write ACK"),
        ):
            transport.write_profile(candidate)
        assert ledger.status().worst_page_program_operations == 2
        assert device.writes[5][1:3] == bytes((0x04, 0x13))
        assert len(device.writes) == 6
        transport.disconnect()

    def test_nonstatic_active_mode_is_not_overwritten(self, tmp_path: Path) -> None:
        """Refuse writes when the verified active mode is not static."""
        profile = bytearray(valid_profile())
        profile[ACTIVE_BASE] = 0x80
        custom_profile = bytes(profile)
        candidate = encode_static_profile(custom_profile, (1, 2, 3))
        device = FakeHidDevice(profile_read_responses(custom_profile))
        ledger = ThorWearLedger(tmp_path / "wear.json")
        transport = Thor660Transport(
            FakeHidApi(device), sleeper=lambda _delay: None, wear_ledger=ledger
        )
        assert transport.connect()
        assert transport.read_profile() == custom_profile
        with pytest.raises(RuntimeError, match="static active mode"):
            transport.write_profile(candidate)
        assert ledger.status().attempted_commits == 0
        assert len(device.writes) == 2
        transport.disconnect()

    def test_bad_first_page_fails_before_profile_is_returned(self) -> None:
        """Reject an unrecognized first response before returning a profile."""
        profile = valid_profile()
        transport, device = make_transport(profile, bytes(REPORT_BYTES))
        assert transport.connect()
        with pytest.raises(RuntimeError, match="ACK nor page zero"):
            transport.read_profile()
        assert len(device.writes) == 1
        transport.disconnect()

    def test_driver_prepares_only_from_a_successful_live_readback(self) -> None:
        """Require verified live data before preparing a corrected profile."""
        profile = valid_profile()
        device = FakeHidDevice(
            [
                feature_response(read_ack()),
                *(
                    feature_response(profile[offset : offset + REPORT_BYTES])
                    for offset in range(0, len(profile), REPORT_BYTES)
                ),
                feature_response(status_response(profile_checksum(profile))),
            ]
        )
        transport = Thor660Transport(FakeHidApi(device), sleeper=lambda _delay: None)
        prepared = Thor660Driver(transport).prepare_static_color((206, 186, 255))
        assert prepared[1:4] == bytes((180, 176, 255))
        assert prepared[4:ACTIVE_BASE] == profile[4:ACTIVE_BASE]
        assert device.closed

    def test_profile_shape_constant_matches_eighteen_reports(self) -> None:
        """Keep the byte count aligned with the captured eighteen-page layout."""
        assert PROFILE_BYTES == BLOCK_COUNT * REPORT_BYTES
