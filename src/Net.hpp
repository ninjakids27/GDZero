#pragma once

// Minimal blocking TCP client. Implemented in Net.cpp, which is compiled without
// the Geode precompiled header so winsock2.h can be included cleanly.

#include <cstddef>
#include <cstdint>
#include <string>

namespace gdzero::net {

// Tries to connect within timeoutMs. Returns true on success.
bool connectTo(const char* host, uint16_t port, int timeoutMs);
bool isConnected();
void disconnect();

// Blocking send/receive of exactly len bytes. On failure the socket is closed.
bool sendAll(const void* data, size_t len);
bool recvAll(void* data, size_t len, int timeoutMs);

std::string lastError();

} // namespace gdzero::net
