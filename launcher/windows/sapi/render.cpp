// SPDX-License-Identifier: Apache-2.0
#include "render.h"
#include <winhttp.h>
#include <cstring>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>

namespace {
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;
constexpr size_t MaxWav = 32 * 1024 * 1024;

struct Internet {
    HINTERNET value;
    explicit Internet(HINTERNET handle) : value(handle) {}
    ~Internet() { if (value) WinHttpCloseHandle(value); }
    Internet(const Internet&) = delete;
    Internet& operator=(const Internet&) = delete;
    operator HINTERNET() const { return value; }
};

std::wstring Env(const wchar_t* name) {
    const auto count = GetEnvironmentVariableW(name, nullptr, 0);
    if (!count) return {};
    std::wstring result(count, L'\0');
    const auto size = GetEnvironmentVariableW(name, result.data(), count);
    if (size >= count) return {};
    result.resize(size);
    return result;
}

std::wstring AuthHeader() {
    auto key = Env(L"CELUNE_API_TOKEN");
    if (key.empty()) {
        auto path = std::filesystem::path(Env(L"LOCALAPPDATA")) / L"Celune" / L"api.key";
        if (auto overridePath = Env(L"CELUNE_SAPI_KEY_FILE"); !overridePath.empty())
            path = overridePath;
        std::ifstream input(path);
        char buffer[4097] = {};
        if (input.getline(buffer, sizeof buffer)) {
            const std::string line(buffer);
            key.assign(line.begin(), line.end());
        }
    }
    if (key.empty() || key.find_first_of(L"\r\n") != std::wstring::npos) return {};
    return L"Authorization: Bearer " + key + L"\r\n";
}

std::string Json(std::wstring_view text, long rate) {
    constexpr char Hex[] = "0123456789abcdef";
    std::string result = "{\"save\":false,\"response_format\":\"wav\",\"content\":\"";
    // Encoding every UTF-16 code unit also preserves supplementary characters.
    for (wchar_t unit : text) {
        result += "\\u";
        for (int shift = 12; shift >= 0; shift -= 4)
            result += Hex[(static_cast<unsigned>(unit) >> shift) & 15];
    }
    result += '"';
    // Each SAPI notch changes Celune's speed by exactly 0.02.
    const auto hundredths = 100 + 2 * std::clamp(rate, -10L, 10L);
    result += ",\"speed\":" + std::to_string(hundredths) + "e-2";
    result += '}';
    return result;
}

struct Reply {
    DWORD status = 0;
    std::wstring location;
    std::vector<unsigned char> data;
};

Reply Request(HINTERNET connection, const wchar_t* verb, const std::wstring& path,
              const std::wstring& auth, const std::string& body,
              Clock::time_point deadline, ISpTTSEngineSite* site = nullptr, size_t limit = MaxWav) {
    Internet request(WinHttpOpenRequest(connection, verb, path.c_str(), nullptr,
                                        WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, 0));
    if (!request) return {};
    DWORD policy = WINHTTP_OPTION_REDIRECT_POLICY_NEVER;
    if (!WinHttpSetOption(request, WINHTTP_OPTION_REDIRECT_POLICY, &policy, sizeof policy))
        return {};
    const auto size = static_cast<DWORD>(body.size());
    const auto headers = auth + L"Content-Type: application/json\r\n";
    if (!WinHttpSendRequest(request, headers.c_str(), static_cast<DWORD>(headers.size()),
                            const_cast<char*>(body.data()), size, size, 0) ||
        !WinHttpReceiveResponse(request, nullptr)) return {};
    Reply reply;
    DWORD length = sizeof reply.status;
    if (!WinHttpQueryHeaders(request, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                             WINHTTP_HEADER_NAME_BY_INDEX, &reply.status, &length,
                             WINHTTP_NO_HEADER_INDEX)) return {};
    if (reply.status == 202) {
        wchar_t location[128] = {};
        length = sizeof location;
        if (WinHttpQueryHeaders(request, WINHTTP_QUERY_LOCATION, WINHTTP_HEADER_NAME_BY_INDEX,
                                location, &length, WINHTTP_NO_HEADER_INDEX))
            reply.location = location;
        return reply;
    }
    if (reply.status != 200) return reply;
    unsigned char buffer[16384];
    for (;;) {
        if (Clock::now() >= deadline || (site && (site->GetActions() & SPVES_ABORT)))
            return {};
        DWORD received = 0;
        if (!WinHttpReadData(request, buffer, sizeof buffer, &received)) return {};
        if (!received) break;
        if (reply.data.size() + received > limit) return {};
        reply.data.insert(reply.data.end(), buffer, buffer + received);
    }
    return reply;
}

bool JobPath(const std::wstring& path) {
    const std::wstring_view prefix = L"/v1/speak/jobs/";
    return path.starts_with(prefix) && path.size() == prefix.size() + 32 &&
        std::all_of(path.begin() + prefix.size(), path.end(), [](wchar_t c) {
            return (c >= L'0' && c <= L'9') || (c >= L'a' && c <= L'f');
        });
}

unsigned ReadLe(const unsigned char* p, unsigned size) {
    unsigned result = 0;
    for (unsigned i = 0; i < size; ++i) result |= unsigned(p[i]) << (8 * i);
    return result;
}

std::vector<short> Decode(const std::vector<unsigned char>& wav, const WAVEFORMATEX& dst) {
    if (wav.size() < 12 || memcmp(wav.data(), "RIFF", 4) ||
        memcmp(wav.data() + 8, "WAVE", 4)) return {};
    unsigned rate = 0, channels = 0, bits = 0;
    const unsigned char* samples = nullptr;
    size_t bytes = 0;
    for (size_t i = 12; i + 8 <= wav.size();) {
        const auto* chunk = wav.data() + i;
        size_t n = ReadLe(chunk + 4, 4);
        i += 8;
        if (n > wav.size() - i) return {};
        const auto* data = wav.data() + i;
        if (!memcmp(chunk, "fmt ", 4)) {
            if (n < 16 || ReadLe(data, 2) != WAVE_FORMAT_PCM) return {};
            channels = ReadLe(data + 2, 2);
            rate = ReadLe(data + 4, 4);
            bits = ReadLe(data + 14, 2);
        } else if (!memcmp(chunk, "data", 4)) {
            samples = data;
            bytes = n;
        }
        i += n + (n & 1);
    }
    if (!samples || rate != 48000 || channels != 2 || bits != 24 || bytes % 6) return {};
    const size_t frames = bytes / 6;
    if (!frames) return {};
    const auto n = static_cast<size_t>(std::ceil(double(frames) * dst.nSamplesPerSec / rate));
    if (n * dst.nBlockAlign > MaxWav) return {};
    std::vector<short> output;
    output.reserve(n * dst.nChannels);
    auto sample = [&](size_t i, unsigned c) {
        auto u = ReadLe(samples + i * 6 + c * 3, 3);
        return (static_cast<int>(u ^ 0x800000) - 0x800000) / 256.0;
    };
    for (size_t i = 0; i < n; ++i) {
        const double pos = double(i) * rate / dst.nSamplesPerSec;
        const size_t a = std::min(static_cast<size_t>(pos), frames - 1);
        const size_t b = std::min(a + 1, frames - 1);
        const auto left = std::lerp(sample(a, 0), sample(b, 0), pos - double(a));
        const auto right = std::lerp(sample(a, 1), sample(b, 1), pos - double(a));
        auto append = [&](double value) {
            output.push_back(static_cast<short>(std::clamp(std::lround(value), -32768L, 32767L)));
        };
        if (dst.nChannels == 1) append((left + right) / 2);
        else { append(left); append(right); }
    }
    return output;
}
}

bool SupportsPcm(const GUID& id, const WAVEFORMATEX* format) noexcept {
    return id == SPDFID_WaveFormatEx && format && format->wFormatTag == WAVE_FORMAT_PCM &&
        (format->nChannels == 1 || format->nChannels == 2) && format->wBitsPerSample == 16 &&
        format->nBlockAlign == format->nChannels * 2 &&
        format->nSamplesPerSec >= 8000 && format->nSamplesPerSec <= 96000;
}

std::vector<short> RenderCelune(std::wstring_view text, const WAVEFORMATEX& format,
                                ISpTTSEngineSite& site, long rate) {
    if (text.empty() || text.size() > 65536) return {};
    Internet session(WinHttpOpen(L"Celune-SAPI/1", WINHTTP_ACCESS_TYPE_NO_PROXY,
                                 WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0));
    if (!session || !WinHttpSetTimeouts(session, 300, 300, 600, 700)) return {};
    INTERNET_PORT port = 2060;
    if (const auto configured = Env(L"CELUNE_SAPI_PORT"); !configured.empty()) {
        unsigned number = 0;
        for (const wchar_t c : configured) {
            if (c < L'0' || c > L'9' || number > 6553) return {};
            number = number * 10 + static_cast<unsigned>(c - L'0');
        }
        if (!number || number > 65535) return {};
        port = static_cast<INTERNET_PORT>(number);
    }
    Internet connection(WinHttpConnect(session, L"127.0.0.1", port, 0));
    if (!connection) return {};
    const auto auth = AuthHeader();
    const auto deadline = Clock::now() + 8s;
    const auto identity = Request(connection, L"GET", L"/v1/version", auth, {}, deadline,
                                  &site, 1024);
    if (identity.status != 200 || identity.data.empty()) return {};
    std::string version(identity.data.begin(), identity.data.end());
    std::erase_if(version, [](char c) { return c == '\r' || c == '\n' || c == '\t'; });
    const auto colon = version.find(':');
    if (colon == std::string::npos ||
        version.substr(0, colon).find("\"version\"") == std::string::npos) return {};
    const auto value = version.find_first_not_of(' ', colon + 1);
    if (value == std::string::npos || !std::string_view(version).substr(value).starts_with("\"Celune "))
        return {};
    if (site.GetActions() & SPVES_ABORT) return {};
    const auto reply = Request(connection, L"POST", L"/v1/speak/async", auth, Json(text, rate), deadline);
    if (reply.status != 202 || !JobPath(reply.location)) return {};
    while (Clock::now() < deadline && !(site.GetActions() & SPVES_ABORT)) {
        auto result = Request(connection, L"GET", reply.location, auth, {}, deadline, &site);
        if (result.status == 200) return Decode(result.data, format);
        if (result.status != 202) break;
        std::this_thread::sleep_for(200ms);
    }
    // Cancel only the API job that belongs to this utterance.
    Request(connection, L"POST", reply.location + L"/cancel", auth, {}, Clock::now() + 1s);
    return {};
}
