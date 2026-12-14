// Render-GPU selection. On Linux the GPU that renders a window of a hybrid laptop is chosen when the process starts
// (Vulkan loader driver selection; NVIDIA PRIME render offload / Mesa DRI_PRIME for OpenGL), so the setting
// `scan.renderGpu` takes effect after a restart: fox-scan applies it by setting these environment variables and
// re-executing itself once, before the graphics stack is initialised.
#pragma once
#include <string>
#include <utility>
#include <vector>

namespace fox::app {

struct GpuEnv {
  std::vector<std::pair<std::string, std::string>> set;  // variables to set
  std::vector<std::string> unset;                        // variables to remove
};

// choice: "auto" (leave the system default: empty result), "integrated" (Mesa/iGPU), "discrete" (NVIDIA offload).
GpuEnv gpuEnvironment(const std::string& choice);

}  // namespace fox::app
