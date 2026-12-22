# Windows SAPI 5 voice

This guide installs Celune as a selectable voice for Windows desktop apps
that use SAPI 5. The adapter uses the voice already active in Celune and
keeps the calling app in control of the audio destination.

## Requirements

- 64-bit Windows, Visual Studio 2022 with the C++ desktop workload and Windows
  SDK, and CMake.
- The [Celune API](../API.md) on loopback port 2060 for Celune speech.
  The Windows fallback does not require the service to be running.
- An installed Windows voice for fallback. Build the adapter for the bitness
  of the speech app, not the bitness of Celune's Python process.

## Build and install

1. Build the 64-bit adapter from the repository root:

   ```powershell
   cmake -S launcher/windows/sapi -B launcher/windows/sapi/build/x64 -G "Visual Studio 17 2022" -A x64
   cmake --build launcher/windows/sapi/build/x64 --config Release
   ```

2. Run the registration script in an elevated 64-bit PowerShell:

   ```powershell
   .\launcher\windows\sapi\install.ps1 -Dll .\launcher\windows\sapi\build\x64\Release\CeluneSapi.dll
   ```

   For a 32-bit SAPI app, configure a separate build directory with `-A Win32`
   and install its DLL with `-Architecture x86`. Installation copies the
   DLL to Program Files and registers the corresponding SAPI registry view.
   It leaves the default voice unchanged.
3. Restart the SAPI app and choose **Celune (SAPI5, 48 kHz)** in its voice list.

Use the default local API key file if Celune generated it. For portable
installs, set `CELUNE_SAPI_KEY_FILE` for the calling app to the portable
`data\api.key`. For a custom API key, set `CELUNE_API_TOKEN` in the
calling app's environment. Restart the app after changing its environment.
Set `CELUNE_SAPI_PORT` in the app environment if the local API uses another port.
The adapter sends text only to loopback and does not follow redirects.

## Fallback and compatibility

The adapter queues a render-only job using the active voice. It does not
change which voice is loaded or play through Celune's separate audio output.
It offers 48 kHz stereo PCM to SAPI and converts the Windows fallback to that
format when needed. Apps can still choose a lower-rate output destination.
If the API is unavailable, the audio
cannot be decoded, or the job takes longer than the eight-second render
window, the complete utterance goes to the fallback. A pending Celune job
is cancelled by its own ID when possible. Longer text may fall back even
while Celune is online. Cancellation by the SAPI app does not trigger a replay.

The adapter prefers the selected Windows Settings voice if it can be
opened as a SAPI engine. It then tries the desktop SAPI default, its saved
preinstallation desktop token, or another installed desktop voice, in
that order. It never uses the Celune token as fallback. It also lets the
native engine handle unsupported SAPI markup. The speed slider uses Celune's
own speed processing. It maps the 21 SAPI settings to 0.80x through 1.20x in
0.02x increments, with 1.00x at the center. For this render-only route, Celune
stretches the completed audio in one pass when Rubber Band is available, avoiding
per-chunk speed artifacts. Rate applies to the next utterance and requires the
updated Celune API as well as the DLL. SAPI speech-start requests count against
the API's configured client rate limit. Version checks, job polling, and
cancellation do not. If a burst reaches the start limit or the pending-job cap,
the adapter uses the installed Windows fallback voice. See the [REST API
guide](../API.md) for rate-limit configuration.

This is a desktop SAPI 5 integration. It does not intercept Narrator,
OneCore, or apps that explicitly select a different voice. The Celune route
returns audio without emitting word timings.

## Verify and remove

Select Celune in a SAPI 5 app and preview with the local API available.
Close Celune or stop its API and preview again. The second preview should
use the installed Windows voice, rather than play nothing. The SDK smoke test
checks both paths with no audible output, using a local loopback test double for
the active route. After building the adapter, run it
from the canonical test suite with its build directory configured:

```powershell
$env:CELUNE_SAPI_BUILD_DIR = "launcher/windows/sapi/build/x64/Release"
uv run --no-sync poe test_sapi_bridge
```

Select another voice in the app and as your SAPI default if applicable.
Then run `.\launcher\windows\sapi\install.ps1 -Remove` in elevated 64-bit
PowerShell, adding `-Architecture x86` for a 32-bit instance. This unregisters
the voice and COM class. The DLL can be removed from Program Files after any
SAPI apps using it have closed.

## See also

- [REST API](../API.md)
- [Speech](../user-guide/speech.md)
