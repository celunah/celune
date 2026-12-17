// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <windows.h>
#include <sapi.h>
#include <sapiddk.h>
#include <string_view>
#include <vector>

// No playback or voice selection occurs here. The caller owns the output site.
std::vector<short> RenderCelune(std::wstring_view text, const WAVEFORMATEX& format,
                                ISpTTSEngineSite& site, long rate);
bool SupportsPcm(const GUID& id, const WAVEFORMATEX* format) noexcept;
HRESULT SpeakFallback(ISpTTSEngine& engine, DWORD flags, REFGUID id, const WAVEFORMATEX* format,
                      const SPVTEXTFRAG* frag, ISpTTSEngineSite& site);
