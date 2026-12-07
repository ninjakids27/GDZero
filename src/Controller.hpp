#pragma once

// What the in-game UI can ask of the agent (implemented in main.cpp).

#include <filesystem>
#include <string>

namespace gdzero {

// Practice and Normal learn. Practice: practice mode with automatic checkpoints. Normal:
// every attempt starts from 0%, like a real run (on a main level: the campaign through all
// main levels). Watch: the trained AI plays in real time without learning. WatchReplay:
// real-time replay of the saved best 0-100% run for the level.
enum class TrainerMode { Practice, Normal, Watch, WatchReplay };

// Starts the Python trainer in the background (stopping any running one first).
bool startTrainer(TrainerMode mode, std::string const& runName, std::string& error);

// Asks the trainer to save and exit; kills it if it doesn't within a few seconds.
void stopTrainer();

// One line describing the trainer's state, for the UI.
std::string trainerStatus();

// Stats for the current level this session (best %, attempts, checkpoint fixes).
std::string sessionSummary();

std::filesystem::path trainerFolder();
std::filesystem::path modelsFolder();

// <models folder>/<run>/campaign.json (written by the trainer in Normal mode on main levels)
std::filesystem::path campaignFile(std::string const& runName);

} // namespace gdzero
