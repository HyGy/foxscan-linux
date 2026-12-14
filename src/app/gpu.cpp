#include "app/gpu.h"

namespace fox::app {

GpuEnv gpuEnvironment(const std::string& choice) {
  GpuEnv e;
  // Open3D's Filament engine uses Vulkan here (it logs "Selected physical device ..." and takes the discrete GPU when
  // the loader lists several). The Vulkan loader variable VK_LOADER_DRIVERS_SELECT (glob list of ICD manifest names)
  // limits the visible GPUs to one vendor family, which is how a choice is forced. The OpenGL variables are kept for
  // the OpenGL fallback backend.
  if (choice == "discrete") {
    e.set = {{"VK_LOADER_DRIVERS_SELECT", "nvidia_icd*"},
             {"__NV_PRIME_RENDER_OFFLOAD", "1"},
             {"__GLX_VENDOR_LIBRARY_NAME", "nvidia"},
             {"__VK_LAYER_NV_optimus", "NVIDIA_only"}};
    e.unset = {"DRI_PRIME"};
  } else if (choice == "integrated") {
    e.set = {{"VK_LOADER_DRIVERS_SELECT", "intel_icd*,radeon_icd*"},
             {"__GLX_VENDOR_LIBRARY_NAME", "mesa"},
             {"DRI_PRIME", "0"}};
    e.unset = {"__NV_PRIME_RENDER_OFFLOAD", "__VK_LAYER_NV_optimus"};
  }
  return e;
}

}  // namespace fox::app
