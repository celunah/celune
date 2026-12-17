// SPDX-License-Identifier: Apache-2.0
#include "render.h"
#include <spError.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>

namespace {
class NativeSite final : public ISpTTSEngineSite {
    ISpTTSEngineSite& target;
    WAVEFORMATEX input;
    WAVEFORMATEX output;
public:
    std::vector<short> audio;
    NativeSite(ISpTTSEngineSite& site, WAVEFORMATEX in, WAVEFORMATEX out)
        : target(site), input(in), output(out) {}

    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID id, void** out) override {
        if (!out) return E_POINTER;
        *out = nullptr;
        if (id != IID_IUnknown && id != __uuidof(ISpTTSEngineSite) &&
            id != __uuidof(ISpEventSink)) return E_NOINTERFACE;
        *out = static_cast<ISpTTSEngineSite*>(this);
        return S_OK;
    }
    ULONG STDMETHODCALLTYPE AddRef() override { return 1; }
    ULONG STDMETHODCALLTYPE Release() override { return 1; }
    DWORD STDMETHODCALLTYPE GetActions() override { return target.GetActions(); }
    HRESULT STDMETHODCALLTYPE GetRate(long* rate) override { return target.GetRate(rate); }
    HRESULT STDMETHODCALLTYPE GetVolume(USHORT* volume) override { return target.GetVolume(volume); }
    HRESULT STDMETHODCALLTYPE GetSkipInfo(SPVSKIPTYPE* type, long* count) override {
        return target.GetSkipInfo(type, count);
    }
    HRESULT STDMETHODCALLTYPE CompleteSkip(long count) override { return target.CompleteSkip(count); }
    HRESULT STDMETHODCALLTYPE GetEventInterest(ULONGLONG* interest) override {
        return target.GetEventInterest(interest);
    }
    HRESULT STDMETHODCALLTYPE AddEvents(const SPEVENT* events, ULONG count) override {
        for (ULONG i = 0; i < count; ++i) {
            SPEVENT event = events[i];
            const auto frame = event.ullAudioStreamOffset / input.nBlockAlign;
            const auto whole = frame / input.nSamplesPerSec;
            const auto remainder = frame % input.nSamplesPerSec;
            if (whole > std::numeric_limits<ULONGLONG>::max() / output.nAvgBytesPerSec - 1)
                return E_INVALIDARG;
            event.ullAudioStreamOffset = whole * output.nAvgBytesPerSec +
                (remainder * output.nSamplesPerSec / input.nSamplesPerSec) * output.nBlockAlign;
            const auto hr = target.AddEvents(&event, 1);
            if (FAILED(hr)) return hr;
        }
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE Write(const void* data, ULONG count, ULONG* written) override {
        if (!written || (!data && count)) return E_POINTER;
        *written = 0;
        if (!count) return S_OK;
        if (count % sizeof(short) || count > 32u * 1024 * 1024 - audio.size() * sizeof(short))
            return E_INVALIDARG;
        try {
            const size_t offset = audio.size();
            audio.resize(offset + count / sizeof(short));
            std::memcpy(audio.data() + offset, data, count);
        } catch (const std::bad_alloc&) {
            return E_OUTOFMEMORY;
        }
        *written = count;
        return S_OK;
    }
};
}

HRESULT SpeakFallback(ISpTTSEngine& engine, DWORD flags, REFGUID id, const WAVEFORMATEX* format,
                      const SPVTEXTFRAG* frag, ISpTTSEngineSite& site) {
    if (!SupportsPcm(id, format)) return engine.Speak(flags, id, format, frag, &site);
    GUID nativeId{};
    WAVEFORMATEX* native = nullptr;
    HRESULT hr = engine.GetOutputFormat(&id, format, &nativeId, &native);
    const std::unique_ptr<WAVEFORMATEX, decltype(&CoTaskMemFree)> guard(native, CoTaskMemFree);
    if (FAILED(hr)) return hr;
    if (!SupportsPcm(nativeId, native)) return SPERR_UNSUPPORTED_FORMAT;
    if (native->nSamplesPerSec == format->nSamplesPerSec && native->nChannels == format->nChannels)
        return engine.Speak(flags, id, format, frag, &site);

    NativeSite buffer(site, *native, *format);
    hr = engine.Speak(flags, nativeId, native, frag, &buffer);
    if (FAILED(hr) || buffer.audio.empty() || (site.GetActions() & SPVES_ABORT)) return hr;
    const size_t frames = buffer.audio.size() / native->nChannels;
    if (!frames || buffer.audio.size() % native->nChannels) return E_FAIL;
    const auto outFrames = (uint64_t(frames) * format->nSamplesPerSec + native->nSamplesPerSec - 1) /
                           native->nSamplesPerSec;
    auto read = [&](size_t i, unsigned channel) {
        return static_cast<double>(buffer.audio[i * native->nChannels + channel]);
    };
    constexpr size_t Chunk = 1024;
    short converted[Chunk * 2];
    for (uint64_t start = 0; start < outFrames;) {
        if (site.GetActions() & SPVES_ABORT) return S_OK;
        const auto count = static_cast<size_t>(std::min<uint64_t>(outFrames - start, Chunk));
        for (size_t i = 0; i < count; ++i) {
            const double phase = double(start + i) * native->nSamplesPerSec / format->nSamplesPerSec;
            const auto a = std::min(static_cast<size_t>(phase), frames - 1);
            const auto b = std::min(a + 1, frames - 1);
            auto interp = [&](unsigned channel) { return std::lerp(read(a, channel), read(b, channel), phase - double(a)); };
            const auto left = interp(0);
            const auto right = native->nChannels == 1 ? left : interp(1);
            if (format->nChannels == 1) converted[i] = static_cast<short>(std::lround((left + right) / 2));
            else {
                converted[2 * i] = static_cast<short>(std::lround(left));
                converted[2 * i + 1] = static_cast<short>(std::lround(right));
            }
        }
        const auto bytes = static_cast<ULONG>(count * format->nBlockAlign);
        ULONG written = 0;
        hr = site.Write(converted, bytes, &written);
        if (FAILED(hr) || written != bytes) return FAILED(hr) ? hr : E_FAIL;
        start += count;
    }
    return S_OK;
}
