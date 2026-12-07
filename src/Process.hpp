#pragma once

// Launches and supervises the Python trainer process. Implemented with the Win32 API in
// Process.cpp (compiled without the Geode precompiled header).

#include <string>

namespace gdzero::process {

// Starts `commandLine` (UTF-8) in `workingDir` with its own console window (minimized,
// so the trainer's log is one click away). The process is tied to GD through a job
// object: if GD exits or crashes, the trainer is killed too. Returns false and fills
// `error` on failure.
bool launch(std::string const& commandLine, std::string const& workingDir, std::string& error);

bool isRunning();

// Waits up to timeoutMs for the process to exit on its own; kills it if it doesn't.
void stop(int timeoutMs);

// Opens a folder in Explorer (creating it if needed). Returns false on failure.
bool openInExplorer(std::string const& folderUtf8);

} // namespace gdzero::process
