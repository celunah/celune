// SPDX-License-Identifier: Apache-2.0
#include "render.h"
#include <wrl/client.h>
#include <cwchar>
#include <iostream>

using Microsoft::WRL::ComPtr;

class Site final : public ISpTTSEngineSite {
public:
    ULONG bytes = 0;
    bool nonzero = false;
    bool abort = false;
    long speechRate = 0;
    uint64_t hash = 14695981039346656037ull;
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID id, void** out) override {
        *out = nullptr;
        if (id != IID_IUnknown && id != __uuidof(ISpTTSEngineSite) &&
            id != __uuidof(ISpEventSink)) return E_NOINTERFACE;
        *out = static_cast<ISpTTSEngineSite*>(this);
        return S_OK;
    }
    ULONG STDMETHODCALLTYPE AddRef() override { return 1; }
    ULONG STDMETHODCALLTYPE Release() override { return 1; }
    HRESULT STDMETHODCALLTYPE AddEvents(const SPEVENT*, ULONG) override { return S_OK; }
    HRESULT STDMETHODCALLTYPE GetEventInterest(ULONGLONG* value) override { *value = 0; return S_OK; }
    DWORD STDMETHODCALLTYPE GetActions() override { return abort ? SPVES_ABORT : 0; }
    HRESULT STDMETHODCALLTYPE Write(const void* data, ULONG count, ULONG* written) override {
        const auto* p = static_cast<const unsigned char*>(data);
        for (ULONG i = 0; i < count; ++i) {
            nonzero |= p[i] != 0;
            hash = (hash ^ p[i]) * 1099511628211ull;
        }
        bytes += count;
        *written = count;
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE GetRate(long* rate) override { *rate = speechRate; return S_OK; }
    HRESULT STDMETHODCALLTYPE GetVolume(USHORT* volume) override { *volume = 100; return S_OK; }
    HRESULT STDMETHODCALLTYPE GetSkipInfo(SPVSKIPTYPE*, long*) override { return E_NOTIMPL; }
    HRESULT STDMETHODCALLTYPE CompleteSkip(long) override { return E_NOTIMPL; }
};

int Test(HMODULE module, bool abort, long rate) {
    constexpr CLSID id{0x4115e86b, 0x746e, 0x4c79, {0xb2, 0x78, 0x91, 0x88, 0x6a, 0x02, 0x82, 0x06}};
    using Entry = HRESULT (WINAPI*)(REFCLSID, REFIID, void**);
    const auto address = GetProcAddress(module, "DllGetClassObject");
    static_assert(sizeof(Entry) == sizeof(address));
    Entry getClass = nullptr;
    memcpy(&getClass, &address, sizeof getClass);
    ComPtr<IClassFactory> factory;
    ComPtr<ISpTTSEngine> engine;
    ComPtr<ISpObjectWithToken> hasToken;
    ComPtr<ISpObjectToken> token;
    if (!getClass || FAILED(getClass(id, IID_PPV_ARGS(factory.GetAddressOf()))) ||
        FAILED(factory->CreateInstance(nullptr, IID_PPV_ARGS(engine.GetAddressOf()))) ||
        FAILED(engine.As(&hasToken)) ||
        FAILED(CoCreateInstance(__uuidof(SpObjectToken), nullptr, CLSCTX_INPROC_SERVER,
                                IID_PPV_ARGS(token.GetAddressOf()))) ||
        FAILED(hasToken->SetObjectToken(token.Get()))) return 2;

    GUID formatId{};
    WAVEFORMATEX* format = nullptr;
    HRESULT hr = engine->GetOutputFormat(nullptr, nullptr, &formatId, &format);
    if (FAILED(hr) || !format) return 3;
    constexpr wchar_t text[] = L"The fallback voice is ready.";
    SPVTEXTFRAG frag{};
    frag.State.eAction = SPVA_Speak;
    frag.State.Volume = 100;
    frag.State.LangID = 0x0809;
    frag.pTextStart = text;
    frag.ulTextLen = static_cast<ULONG>(std::size(text) - 1);
    Site site;
    site.abort = abort;
    site.speechRate = rate;
    const auto channels = format->nChannels;
    const auto bits = format->wBitsPerSample;
    const auto sampleRate = format->nSamplesPerSec;
    hr = engine->Speak(0, formatId, format, &frag, &site);
    CoTaskMemFree(format);
    std::cout << "hr=" << std::hex << hr << " hash=" << site.hash << std::dec
              << " bytes=" << site.bytes << " rate=" << sampleRate
              << " channels=" << channels << " bits=" << bits << '\n';
    return SUCCEEDED(hr) && (abort ? site.bytes == 0 : site.nonzero) ? 0 : 4;
}

int wmain(int argc, wchar_t** argv) {
    if (argc < 2 || argc > 3) return 1;
    if (FAILED(CoInitializeEx(nullptr, COINIT_MULTITHREADED))) return 1;
    HMODULE module = LoadLibraryW(argv[1]);
    const bool abort = argc == 3 && !wcscmp(argv[2], L"--abort");
    const auto rate = argc == 3 && !abort ? wcstol(argv[2], nullptr, 10) : 0L;
    const int result = module ? Test(module, abort, rate) : 1;
    if (module) FreeLibrary(module);
    CoUninitialize();
    return result;
}
