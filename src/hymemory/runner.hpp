#pragma once

#include <gufo/ext/text.hpp>
#include <memory>
#include <string>

namespace hymemory {
std::shared_ptr<gufo::ext::TextModelRunner> CreateRunner(
    const gufo::ext::TextRunnerOptions& options, std::string* error);
}
