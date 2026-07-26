#include "backend/backend.h"
#include "backend/cpu_backend.h"

std::unique_ptr<Backend> create_backend(BackendType type) {
  if (type == BackendType::CPU)
    return std::make_unique<CPUBackend>();
  return std::make_unique<CPUBackend>();
}
