// SPDX-License-Identifier: Apache-2.0
#include "render.h"
#include <wrl/client.h>
#include <algorithm>
#include <atomic>
#include <new>
#include <string>

using Microsoft::WRL::ComPtr;

namespace {
constexpr CLSID EngineId{0x4115e86b, 0x746e, 0x4c79, {0xb2, 0x78, 0x91, 0x88, 0x6a, 0x02, 0x82, 0x06}};
std::atomic<long> objects{0};
std::atomic<long> locks{0};

struct Counted {
    Counted() { ++objects; }
    ~Counted() { --objects; }
};

ComPtr<ISpTTSEngine> NativeEngine(ISpObjectToken* token) {
    ComPtr<ISpTTSEngine> engine;
    if (!token) return engine;
    wchar_t* clsid = nullptr;
    if (FAILED(token->GetStringValue(L"CLSID", &clsid))) return engine;
    CLSID id{};
    const HRESULT parsed = CLSIDFromString(clsid, &id);
    CoTaskMemFree(clsid);
    if (FAILED(parsed) || id == EngineId) return engine;
    token->CreateInstance(nullptr, CLSCTX_ALL, IID_PPV_ARGS(engine.GetAddressOf()));
    return engine;
}

ComPtr<ISpTTSEngine> EngineByTokenId(const wchar_t* id) {
    ComPtr<ISpObjectToken> token;
    if (id && SUCCEEDED(CoCreateInstance(__uuidof(SpObjectToken), nullptr, CLSCTX_INPROC_SERVER,
                                        IID_PPV_ARGS(token.GetAddressOf()))) &&
        SUCCEEDED(token->SetId(nullptr, id, FALSE)))
        return NativeEngine(token.Get());
    return {};
}

ComPtr<ISpTTSEngine> SystemEngine(ISpObjectToken* self) {
    // The Windows Settings voice and the classic desktop SAPI default can differ.
    wchar_t selected[1024] = {};
    DWORD size = sizeof selected;
    if (RegGetValueW(HKEY_CURRENT_USER, L"SOFTWARE\\Microsoft\\Speech_OneCore\\Voices",
                     L"DefaultTokenId", RRF_RT_REG_SZ, nullptr, selected, &size) == ERROR_SUCCESS)
        if (auto engine = EngineByTokenId(selected)) return engine;
    ComPtr<ISpObjectTokenCategory> category;
    const bool desktop = SUCCEEDED(CoCreateInstance(__uuidof(SpObjectTokenCategory), nullptr,
        CLSCTX_INPROC_SERVER, IID_PPV_ARGS(category.GetAddressOf()))) &&
        SUCCEEDED(category->SetId(SPCAT_VOICES, FALSE));
    wchar_t* id = nullptr;
    if (desktop && SUCCEEDED(category->GetDefaultTokenId(&id))) {
        auto engine = EngineByTokenId(id);
        CoTaskMemFree(id);
        if (engine) return engine;
    }
    wchar_t* saved = nullptr;
    if (self && SUCCEEDED(self->GetStringValue(L"FallbackTokenId", &saved))) {
        auto engine = EngineByTokenId(saved);
        CoTaskMemFree(saved);
        if (engine) return engine;
    }
    ComPtr<IEnumSpObjectTokens> tokens;
    if (desktop && SUCCEEDED(category->EnumTokens(nullptr, nullptr, tokens.GetAddressOf()))) {
        ComPtr<ISpObjectToken> token;
        while (tokens->Next(1, token.ReleaseAndGetAddressOf(), nullptr) == S_OK)
            if (auto engine = NativeEngine(token.Get())) return engine;
    }
    return {};
}

class Engine final : public ISpTTSEngine, public ISpObjectWithToken, private Counted {
    std::atomic<ULONG> references{1};
    ComPtr<ISpObjectToken> token;
    ComPtr<ISpTTSEngine> fallback;

public:
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID id, void** out) override {
        if (!out) return E_POINTER;
        *out = nullptr;
        if (id == IID_IUnknown || id == __uuidof(ISpTTSEngine))
            *out = static_cast<ISpTTSEngine*>(this);
        else if (id == __uuidof(ISpObjectWithToken))
            *out = static_cast<ISpObjectWithToken*>(this);
        else return E_NOINTERFACE;
        AddRef();
        return S_OK;
    }
    ULONG STDMETHODCALLTYPE AddRef() override { return ++references; }
    ULONG STDMETHODCALLTYPE Release() override {
        const auto count = --references;
        if (!count) delete this;
        return count;
    }

    HRESULT STDMETHODCALLTYPE SetObjectToken(ISpObjectToken* selected) override {
        if (!selected) return E_INVALIDARG;
        if (token) return E_UNEXPECTED;
        token = selected;
        fallback = SystemEngine(token.Get());
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE GetObjectToken(ISpObjectToken** out) override {
        if (!out) return E_POINTER;
        return token.CopyTo(out);
    }

    HRESULT STDMETHODCALLTYPE GetOutputFormat(const GUID* requested, const WAVEFORMATEX* wave,
                                              GUID* id, WAVEFORMATEX** out) override {
        if (!id || !out) return E_POINTER;
        if (requested && *requested != SPDFID_WaveFormatEx && fallback)
            return fallback->GetOutputFormat(requested, wave, id, out);
        *out = static_cast<WAVEFORMATEX*>(CoTaskMemAlloc(sizeof(WAVEFORMATEX)));
        if (!*out) return E_OUTOFMEMORY;
        **out = {WAVE_FORMAT_PCM, 2, 48000, 192000, 4, 16, 0};
        *id = SPDFID_WaveFormatEx;
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE Speak(DWORD flags, REFGUID id, const WAVEFORMATEX* format,
                                    const SPVTEXTFRAG* frag, ISpTTSEngineSite* site) override {
        if (!site || !frag) return E_POINTER;
        auto native = [&]() {
            if (site->GetActions() & SPVES_ABORT) return S_OK;
            return fallback ? SpeakFallback(*fallback.Get(), flags, id, format, frag, *site) : E_FAIL;
        };
        if (site->GetActions() & SPVES_ABORT) return S_OK;
        if (!SupportsPcm(id, format) || flags) return native();
        long rate = 0;
        if (FAILED(site->GetRate(&rate))) return native();
        std::vector<short> audio;
        try {
            std::wstring plain;
            for (auto* part = frag; part; part = part->pNext) {
                const auto& state = part->State;
                if (state.eAction != SPVA_Speak || state.RateAdj || state.PitchAdj.MiddleAdj ||
                    state.PitchAdj.RangeAdj || state.Volume != 100 ||
                    (part->ulTextLen && !part->pTextStart) ||
                    part->ulTextLen > 65536 - plain.size())
                    return native();
                if (part->ulTextLen) plain.append(part->pTextStart, part->ulTextLen);
            }
            if (plain.empty()) return S_OK;
            audio = RenderCelune(plain, *format, *site, rate);
        } catch (...) {
            return native();
        }
        if (audio.empty()) return native();

        // Do not change engines once any samples have been handed to SAPI.
        for (size_t offset = 0; offset < audio.size();) {
            if (site->GetActions() & SPVES_ABORT) return S_OK;
            const size_t count = std::min<size_t>(audio.size() - offset, 4096);
            USHORT volume = 100;
            site->GetVolume(&volume);
            if (volume < 100) {
                for (size_t i = offset; i < offset + count; ++i)
                    audio[i] = static_cast<short>((audio[i] * volume) / 100);
            }
            ULONG written = 0;
            const ULONG bytes = static_cast<ULONG>(count * sizeof(short));
            HRESULT hr = site->Write(audio.data() + offset, bytes, &written);
            if (FAILED(hr)) return hr;
            if (written != bytes) return E_FAIL;
            offset += count;
        }
        return S_OK;
    }
};

class Factory final : public IClassFactory, private Counted {
    std::atomic<ULONG> references{1};
public:
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID id, void** out) override {
        if (!out) return E_POINTER;
        *out = nullptr;
        if (id != IID_IUnknown && id != IID_IClassFactory) return E_NOINTERFACE;
        *out = static_cast<IClassFactory*>(this);
        AddRef();
        return S_OK;
    }
    ULONG STDMETHODCALLTYPE AddRef() override { return ++references; }
    ULONG STDMETHODCALLTYPE Release() override {
        const auto count = --references;
        if (!count) delete this;
        return count;
    }
    HRESULT STDMETHODCALLTYPE CreateInstance(IUnknown* outer, REFIID id, void** out) override {
        if (!out) return E_POINTER;
        *out = nullptr;
        if (outer) return CLASS_E_NOAGGREGATION;
        auto* engine = new (std::nothrow) Engine;
        if (!engine) return E_OUTOFMEMORY;
        const auto hr = engine->QueryInterface(id, out);
        engine->Release();
        return hr;
    }
    HRESULT STDMETHODCALLTYPE LockServer(BOOL lock) override {
        if (lock) ++locks;
        else --locks;
        return S_OK;
    }
};
}

extern "C" HRESULT WINAPI DllGetClassObject(REFCLSID clsid, REFIID id, void** out) {
    if (!out) return E_POINTER;
    *out = nullptr;
    if (clsid != EngineId) return CLASS_E_CLASSNOTAVAILABLE;
    auto* factory = new (std::nothrow) Factory;
    if (!factory) return E_OUTOFMEMORY;
    const auto hr = factory->QueryInterface(id, out);
    factory->Release();
    return hr;
}

extern "C" HRESULT WINAPI DllCanUnloadNow() {
    return objects == 0 && locks == 0 ? S_OK : S_FALSE;
}
