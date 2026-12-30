# Glow drivers

This page defines the output boundary for Celune's speaking-aware lighting and
the safety limits of the supported device adapters.

## Package boundaries

- `celune/glow/core.py` owns effect state, audio-driven brightness, transitions,
  and lifecycle.
- `celune/glow/registry.py` creates the OpenRGB, Kraken V4, and Thor 660
  adapters.
- `celune/glow/ext/openrgb.py` owns OpenRGB network output and its existing
  green-suppression correction.
- `celune/glow/ext/chroma/kraken.py` owns direct Kraken V4 HID output, collection
  matching, correction, and frame pacing.
- `celune/glow/ext/thor660.py` owns Thor profile validation, correction,
  readback-gated preparation, and the low-rate queued driver.
- `celune/glow/ext/thor660_transport.py` owns exact MI_00 feature access,
  captured read/write transactions, and profile/checksum verification.
- `celune/glow/ext/thor660_wear.py` owns the durable cross-process flash-wear
  ledger and its conservative operation budget.

The shared effect engine sends canonical, brightness-scaled RGB. Each adapter
applies its own correction exactly once at physical output. The old
`celune.chroma` module remains a compatibility import for `AudioRGBGlow`.

## Device behavior

### OpenRGB

OpenRGB keeps its existing server address, port, device selection, and output
behavior. Its prior green-suppression mapping now lives only in the OpenRGB
adapter. It is not applied to the canonical color or to other devices.

### Kraken V4

The direct driver accepts only VID/PID `1532:056C` with path collection
`MI_05 Col04` and HID usage `0xFF14:1`. It sends the verified 64-byte output
report, with nine uniform RGB triplets. The separate `Col05` LampArray and all
other collections are ignored. One uniform output frame is verified against the
supplied capture and the hardware report. Nine independent physical lighting
zones and sustained update smoothness are not confirmed.

HID support is an optional dependency. The setup helper installs the
`glow-hid` extra into the matching `.venv`, and manual sync commands must include
that extra. At runtime, compiled releases resolve `hid` from their matching
`.venv`; Nuitka does not bundle it or other third-party Python packages. For
example, with the CUDA 13.2 extra:

```bash
uv sync --extra glow-hid --extra cu132
```

The driver deduplicates output and caps updates at five frames per second. It
sends black immediately for shutdown. No Chroma SDK or Synapse call is used by
this direct path.

### Thor 660

The Thor 660 adapter targets VID/PID `331A:5006`, firmware v1.03. It is marked
`supports_realtime=False`, `supports_low_rate_updates=True`,
`supports_per_key=True`, `native_effects=True`, and `persistence="flash"`. Its
proposed color correction remains provisional. Low-rate writes are enabled only
when the live profile is in the captured static mode. Other active modes, including
the custom per-key mode, are left untouched.

`read_profile()` opens only the exact MI_00 collection, requests the 18-page
profile with feature command `04 12`, then verifies the `04 02` device checksum.
It accepts the measured ACK-then-data response and the measured data-first
response. The first page in the data-first variant is accepted only when all
four mode signatures match. A complete 1152-byte profile must pass structural
validation and checksum comparison before it is returned. A pending response
has a bounded retry count. Missing, malformed, incomplete, or mismatched data
raises and cannot feed profile preparation.

`prepare_static_color(rgb)` and
`prepare_per_key_colors(updates, custom_active)` each perform a fresh successful
readback before returning modified profile bytes. The engine writer changes only
the static mode's RGB bytes and matching active record, preserving every other
byte. It requires a live readback in the current connection and fails closed if
the active profile is not the verified static mode.

Startup and shutdown fades are sent through a single-slot worker queue at no
more than five updates per second. New pending values replace stale queued frames,
and writes never block OpenRGB or Kraken. Thor's startup fade maps the engine's
idle transition to full selected-color brightness, then bypasses the shared
output gate for its final frame. Its shutdown fade starts from that full
brightness and returns to black. Realtime drivers retain the engine's normal
idle-level fade. The writer verifies the captured handshake, page-count ACK,
device checksum, and a complete profile readback when the device connection
closes. It does not retry an ambiguous commit. Profile transactions take
substantially longer than a direct RGB HID frame, so five FPS is a ceiling, not
a guaranteed physical update rate.

Speech-reactive brightness is never routed to Thor. Seasonal updates are
simplified to one static palette color per effect change: June lavender,
Halloween red, and Christmas blue. Thor does not run the existing pulse,
brightness-cycle, or rotating Christmas animation. The captured write protocol
persists every profile update to flash, so changes are limited to startup and
shutdown fades plus these discrete seasonal changes.

The wear ledger at Celune's app-data path `glow/thor660-wear.json` records two
worst-page program operations before each `04 13` attempt, including ambiguous
failures. It warns at 4,500 operations and refuses writes above 5,000. This
user-approved automatic mode supersedes the earlier two-commits-per-day and
60-second-spacing recommendation. The cap allows 2,500 full-profile commits,
or about 250 days at ten commits per day, excluding unknown prior device wear.
This is a Celune-side budget, not a remaining-life estimate. The captures
physically verify Esc at slot 1, A at slot 56, and Space at slot 94. The other
58 positions in the supplied 61-key map are inferred from the vendor map, not
individually confirmed. No per-key hardware writer is enabled.

## API and errors

`encode_frame(rgb)` returns the Kraken's 64-byte report and raises `ValueError`
for non-byte RGB channels. `is_lighting_collection(record)` returns true only
for the exact verified Kraken collection.

- `read_profile() -> bytes` opens the exact HID handle when needed, reads all
  18 pages, and returns a validated 1152-byte profile. It raises `RuntimeError`
  for unavailable devices, incomplete reads, or checksum mismatches, and
  `ValueError` for an unknown profile structure.
- `prepare_static_color(rgb: RGB) -> bytes` and
  `prepare_per_key_colors(updates: dict[int, RGB], custom_active: bytes) -> bytes`
  each require a fresh live readback and return modified copies without writing.
  They raise `RuntimeError` for failed readback and `ValueError` for invalid data.
- `set_color(rgb: RGB) -> bool` queues one corrected static-mode update for the
  background writer. It returns `False` when disconnected, failed, or duplicate,
  and `True` when queued. It raises `ValueError` for invalid RGB. Completion is
  asynchronous, and a queued value may replace an older pending frame.
- `Thor660Transport.write_profile(profile: bytes) -> None` requires a successful
  live profile read in the current connection and the captured static active
  mode. It preserves unrelated bytes, durably charges wear before `04 13`, and
  verifies the device checksum. It raises `RuntimeError` on transport, ACK,
  checksum, or wear-budget failure and never retries an ambiguous transaction.

A successful write is fully read back and compared before the driver releases
its HID handle. Read-only profile preparation does not commit anything.

A safe, copyable encoder example is:

```python
from celune.glow.ext.chroma.kraken import encode_frame

report = encode_frame((163, 107, 255))
assert len(report) == 64
```

Profile preparation obtains its own current profile snapshot through
`read_profile()`. This example returns bytes without committing them:

```python
from celune.glow.ext.thor660 import Thor660Driver

prepared = Thor660Driver().prepare_static_color((206, 186, 255))
assert len(prepared) == 1152
```

A runtime update is queued and drained on disconnect:

```python
from celune.glow.ext.thor660 import Thor660Driver

driver = Thor660Driver()
if not driver.connect():
    raise RuntimeError(driver.last_error or "Thor 660 is unavailable")
try:
    driver.set_color((206, 186, 255))
finally:
    driver.disconnect()
```

This requires the `glow-hid` extra and the captured static active mode. Each
actual color update persists the full profile to flash.

## Verification

Run the canonical project CI gate with:

```bash
python scripts/run_ci.py
```

The Kraken frame was also compared with the supplied HID capture. The Thor
codec was compared with the supplied static and per-key transactions, including
all captured checksums. Automated tests cover both read response orders, the
captured write handshake and page sequence, device checksums, final readback,
ambiguous failures, the wear ledger, low-rate coalescing, and speech isolation.
On the attached keyboard, one update through the integrated driver passed the
full checksum/readback path, then the original 1152-byte profile was restored
and verified byte-for-byte. This single controlled test does not establish
sustained fade cadence or visually validate the provisional color correction.

## Troubleshooting

- If Kraken output is unavailable, install the `glow-hid` extra and verify the
  exact `MI_05 Col04` collection is not claimed by another process.
- If no realtime lighting adapter connects, Celune logs that presence lighting
  is unavailable and continues without it.
- If a Thor read or write fails, do not replay a capture or automatically retry.
  Close Genesis and other Thor clients, inspect `last_error`, reconnect to the
  exact MI_00 collection, and require a complete checksum-verified readback.
  Ambiguous write failures still count against the durable wear ledger.

## See also

- [Installation](../getting-started/installation.md)
- [Source map](../reference/source-map.md)
