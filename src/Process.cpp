// Compiled with SKIP_PRECOMPILE_HEADERS (see CMakeLists.txt).
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>

#include <vector>

#include "Process.hpp"

namespace gdzero::process {

namespace {
HANDLE g_process = nullptr;
HANDLE g_job = nullptr;

std::wstring widen(std::string const& s) {
    if (s.empty()) return {};
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    std::wstring out(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), n);
    return out;
}

std::string lastErrorText(char const* what) {
    DWORD code = GetLastError();
    char* msg = nullptr;
    FormatMessageA(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
                   nullptr, code, 0, reinterpret_cast<LPSTR>(&msg), 0, nullptr);
    std::string text = std::string(what) + ": " + (msg ? msg : "error " + std::to_string(code));
    if (msg) LocalFree(msg);
    while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) text.pop_back();
    return text;
}

void closeHandles() {
    if (g_process) {
        CloseHandle(g_process);
        g_process = nullptr;
    }
}

HANDLE job() {
    if (g_job) return g_job;
    g_job = CreateJobObjectW(nullptr, nullptr);
    if (g_job) {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION info{};
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        SetInformationJobObject(g_job, JobObjectExtendedLimitInformation, &info, sizeof(info));
    }
    return g_job;
}
} // namespace

bool launch(std::string const& commandLine, std::string const& workingDir, std::string& error) {
    if (isRunning()) {
        error = "the trainer is already running";
        return false;
    }
    closeHandles();

    std::wstring cmd = widen(commandLine);
    std::vector<wchar_t> cmdBuf(cmd.begin(), cmd.end());
    cmdBuf.push_back(L'\0');
    std::wstring dir = widen(workingDir);

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_SHOWMINNOACTIVE;
    PROCESS_INFORMATION pi{};

    if (!CreateProcessW(nullptr, cmdBuf.data(), nullptr, nullptr, FALSE,
                        CREATE_NEW_CONSOLE | CREATE_SUSPENDED, nullptr,
                        dir.empty() ? nullptr : dir.c_str(), &si, &pi)) {
        error = lastErrorText("could not start the trainer");
        return false;
    }
    if (auto j = job()) AssignProcessToJobObject(j, pi.hProcess);
    ResumeThread(pi.hThread);
    CloseHandle(pi.hThread);
    g_process = pi.hProcess;
    return true;
}

bool isRunning() {
    if (!g_process) return false;
    if (WaitForSingleObject(g_process, 0) == WAIT_TIMEOUT) return true;
    closeHandles();
    return false;
}

void stop(int timeoutMs) {
    if (!g_process) return;
    if (WaitForSingleObject(g_process, static_cast<DWORD>(timeoutMs)) == WAIT_TIMEOUT) {
        // The trainer runs under cmd.exe; kill the whole job so python goes too.
        if (g_job) TerminateJobObject(g_job, 1);
        else TerminateProcess(g_process, 1);
        WaitForSingleObject(g_process, 2000);
    }
    closeHandles();
}

bool openInExplorer(std::string const& folderUtf8) {
    std::wstring path = widen(folderUtf8);
    for (auto& c : path) {
        if (c == L'/') c = L'\\'; // the shell rejects forward slashes
    }
    CreateDirectoryW(path.c_str(), nullptr);
    auto rc = reinterpret_cast<INT_PTR>(
        ShellExecuteW(nullptr, L"explore", path.c_str(), nullptr, nullptr, SW_SHOWNORMAL));
    return rc > 32;
}

} // namespace gdzero::process
