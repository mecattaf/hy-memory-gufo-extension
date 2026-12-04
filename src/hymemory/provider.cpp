#include <gufo/ext/registry.hpp>

#if defined(HYMEMORY_PROVIDER_RUNTIME)
#include <gufo/ext/generated/hymemory_constants.hpp>
#include <gufo/ext/text.hpp>

#include "model_files.hpp"
#include "runner.hpp"

void hymemory_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(
      gufo::ext::generated::extension_hymemory::kProvider_hy_memory_30b_a3b);
  registry.AddTextProvider({
      .id = "hy-memory-30b-a3b",
      .probe = &hymemory::ProbeModel,
      .create = &hymemory::CreateRunner,
  });
}
#else
void hymemory_register(gufo::ext::Registry&) {}
#endif
