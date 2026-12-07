// Compiled with SKIP_PRECOMPILE_HEADERS (see CMakeLists.txt): winsock2.h must come
// before windows.h, which the Geode PCH would otherwise pull in first.
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>

#include "Net.hpp"

namespace gdzero::net {

namespace {
SOCKET g_sock = INVALID_SOCKET;
bool g_wsaReady = false;
std::string g_lastError;

void setError(const char* what) {
    g_lastError = std::string(what) + " (WSA error " + std::to_string(WSAGetLastError()) + ")";
}

bool ensureWsa() {
    if (g_wsaReady) return true;
    WSADATA data;
    if (WSAStartup(MAKEWORD(2, 2), &data) != 0) {
        setError("WSAStartup failed");
        return false;
    }
    g_wsaReady = true;
    return true;
}
} // namespace

bool connectTo(const char* host, uint16_t port, int timeoutMs) {
    if (!ensureWsa()) return false;
    disconnect();

    SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET) {
        setError("socket() failed");
        return false;
    }

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (inet_pton(AF_INET, host, &addr.sin_addr) != 1) {
        g_lastError = "bad host address";
        closesocket(s);
        return false;
    }

    // Non-blocking connect with a timeout: on Windows a refused localhost connect can
    // otherwise stall for ~2 seconds while it retries.
    u_long nonBlocking = 1;
    ioctlsocket(s, FIONBIO, &nonBlocking);
    int rc = ::connect(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
    if (rc == SOCKET_ERROR && WSAGetLastError() != WSAEWOULDBLOCK) {
        setError("connect() failed");
        closesocket(s);
        return false;
    }
    if (rc == SOCKET_ERROR) {
        fd_set writeSet, errSet;
        FD_ZERO(&writeSet);
        FD_ZERO(&errSet);
        FD_SET(s, &writeSet);
        FD_SET(s, &errSet);
        timeval tv{timeoutMs / 1000, (timeoutMs % 1000) * 1000};
        rc = select(0, nullptr, &writeSet, &errSet, &tv);
        if (rc <= 0 || FD_ISSET(s, &errSet) || !FD_ISSET(s, &writeSet)) {
            g_lastError = rc == 0 ? "connect timed out" : "connection refused";
            closesocket(s);
            return false;
        }
    }
    nonBlocking = 0;
    ioctlsocket(s, FIONBIO, &nonBlocking);

    BOOL noDelay = TRUE;
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&noDelay), sizeof(noDelay));

    g_sock = s;
    g_lastError.clear();
    return true;
}

bool isConnected() {
    return g_sock != INVALID_SOCKET;
}

void disconnect() {
    if (g_sock != INVALID_SOCKET) {
        closesocket(g_sock);
        g_sock = INVALID_SOCKET;
    }
}

bool sendAll(const void* data, size_t len) {
    if (g_sock == INVALID_SOCKET) return false;
    auto p = static_cast<const char*>(data);
    while (len > 0) {
        int n = send(g_sock, p, static_cast<int>(len), 0);
        if (n == SOCKET_ERROR || n == 0) {
            setError("send() failed");
            disconnect();
            return false;
        }
        p += n;
        len -= static_cast<size_t>(n);
    }
    return true;
}

bool recvAll(void* data, size_t len, int timeoutMs) {
    if (g_sock == INVALID_SOCKET) return false;
    DWORD tv = static_cast<DWORD>(timeoutMs);
    setsockopt(g_sock, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
    auto p = static_cast<char*>(data);
    while (len > 0) {
        int n = recv(g_sock, p, static_cast<int>(len), 0);
        if (n == SOCKET_ERROR || n == 0) {
            setError(n == 0 ? "trainer closed the connection" : "recv() failed");
            disconnect();
            return false;
        }
        p += n;
        len -= static_cast<size_t>(n);
    }
    return true;
}

std::string lastError() {
    return g_lastError;
}

} // namespace gdzero::net
