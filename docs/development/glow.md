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
- `celune/glow/ext/thor660.py` owns a transport-free Thor 660 profile codec. It
  does not open HID or write flash.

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

HID support is an optional dependency, but the setup helper and release builds
include it by default. Manual sync commands must include the `glow-hid` extra.
Nuitka explicitly includes the `hid` extension module for compiled releases. For
example, with the CUDA 13.2 extra:

```bash
uv sync --extra glow-hid --extra cu132
```

The driver deduplicates output and caps updates at five frames per second. It
sends black immediately for shutdown. No Chroma SDK or Synapse call is used by
this direct path.

### Thor 660

The Thor 660 adapter exposes static and per-key profile preparation for VID/PID
`331A:5006`, firmware v1.03. It is marked `supports_realtime=False`,
`supports_per_key=True`, `native_effects=True`, and `persistence="flash"`. The
engine never routes audio frames to it. Its proposed color correction remains
provisional.

`prepare_static_color(profile, rgb)` validates a caller-supplied 1152-byte
profile, applies the Thor correction, and returns a prepared profile.
`prepare_per_key_colors(profile, updates, custom_active)` prepares selected
slots while preserving unrelated profile bytes. Neither method writes hardware.
The captures physically verify Esc at slot 1, A at slot 56, and Space at slot
94. The other 58 positions in the supplied 61-key map are inferred from the
vendor map, not individually confirmed. Captures verify the handshake
calculation, profile shape, mode records, payload, and additive checksum, but a
safe live profile readback and independent direct write have not been verified.
Do not replay captured profiles or add a live writer until that readback path is
proven. This fail-closed boundary prevents accidental flash wear.

## API and errors

`encode_frame(rgb)` returns the Kraken's 64-byte report and raises `ValueError`
for non-byte RGB channels. `is_lighting_collection(record)` returns true only
for the exact verified Kraken collection.

`Thor660Driver.prepare_static_color(profile, rgb)` and
`prepare_per_key_colors(profile, updates, custom_active)` return validated
profile bytes without side effects. They raise `ValueError` for malformed
profiles, invalid colors, slots, or custom-mode records. `set_color(rgb)`
deliberately raises `RuntimeError` because Thor output is not realtime and no
verified write transport is enabled.

A safe, copyable encoder example is:

```python
from celune.glow.ext.chroma.kraken import encode_frame

report = encode_frame((163, 107, 255))
assert len(report) == 64
```

For Thor profile preparation, `current_profile` must come from a current,
validated profile snapshot. The returned bytes are not sent to the keyboard, and
this repository does not yet include a verified live reader to obtain that
snapshot.

## Verification

Run the canonical project CI gate with:

```bash
python scripts/run_ci.py
```

The Kraken frame was also compared with the supplied HID capture. The Thor
codec was compared with the supplied static and per-key transactions, including
all captured checksums. These checks establish protocol encoding, not untested
hardware persistence, long-term smoothness, or Thor direct-write safety.

## Troubleshooting

- If Kraken output is unavailable, install the `glow-hid` extra and verify the
  exact `MI_05 Col04` collection is not claimed by another process.
- If no realtime lighting adapter connects, Celune logs that presence lighting
  is unavailable and continues without it.
- If a Thor profile fails validation, do not relax the checks or substitute a
  stale capture. Obtain a current profile and verify the live readback contract
  first.

## See also

- [Installation](../getting-started/installation.md)
- [Source map](../reference/source-map.md)
