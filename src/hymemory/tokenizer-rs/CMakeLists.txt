# Parent: add_subdirectory(src/hymemory/tokenizer-rs), then link
# hymemory_hf_tokenizer together with tokenizer.cpp and gufo_ext_runtime.
# Prepare Cargo.lock dependencies explicitly before configure (or set
# CARGO_HOME to Nix's vendored dependency tree). Build never downloads.
# extension.json has no field for build tools, so configure checks the Rust
# toolchain and the locked sources offline and names what is missing.
find_program(HYMEMORY_CARGO cargo)
find_program(HYMEMORY_RUSTC rustc)
foreach(_hymemory_tool IN ITEMS HYMEMORY_CARGO HYMEMORY_RUSTC)
  if(NOT ${_hymemory_tool} OR NOT EXISTS "${${_hymemory_tool}}")
    message(FATAL_ERROR "hymemory builds its tokenizer from Rust sources and "
      "needs cargo and rustc (Rust 1.88 or newer); ${_hymemory_tool} is "
      "'${${_hymemory_tool}}'. Use Gufo's development shell (nix develop) or "
      "put a Rust toolchain on PATH, then rerun.")
  endif()
endforeach()
set(_hymemory_cargo_dir "${CMAKE_CURRENT_BINARY_DIR}/cargo")
set(_hymemory_tokenizer_archive "${_hymemory_cargo_dir}/release/libhymemory_tokenizer.a")
set(_hymemory_cargo_flags --frozen)
# The only configure-time process: offline, it reads every locked package
# manifest, compiles nothing and runs no build script or proc-macro.
execute_process(
  COMMAND "${CMAKE_COMMAND}" -E env "RUSTC=${HYMEMORY_RUSTC}"
          "${HYMEMORY_CARGO}" metadata --format-version 1 --frozen
          --manifest-path "${CMAKE_CURRENT_SOURCE_DIR}/Cargo.toml"
  WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  RESULT_VARIABLE _hymemory_cargo_result
  OUTPUT_QUIET
  ERROR_VARIABLE _hymemory_cargo_error)
if(NOT _hymemory_cargo_result EQUAL 0)
  message(FATAL_ERROR "hymemory: the crates pinned by Cargo.lock are not "
    "available offline, and configure and build never download them (Cargo "
    "--frozen). Fetch them once from a checkout of this extension at the same "
    "revision, into the CARGO_HOME this installation uses, then rerun. Cargo "
    "1.78 or newer is needed to read this lockfile (version = 4):\n"
    "  cargo fetch --locked --manifest-path src/hymemory/tokenizer-rs/Cargo.toml\n"
    "  nix develop --command cargo fetch --locked --manifest-path src/hymemory/tokenizer-rs/Cargo.toml\n"
    "cargo metadata said (${_hymemory_cargo_result}):\n${_hymemory_cargo_error}")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/Cargo.toml" "${CMAKE_CURRENT_SOURCE_DIR}/Cargo.lock")
add_custom_command(
  OUTPUT "${_hymemory_tokenizer_archive}"
  COMMAND "${CMAKE_COMMAND}" -E env CARGO_TARGET_DIR=${_hymemory_cargo_dir}
          RUSTC=${HYMEMORY_RUSTC}
          CC=${CMAKE_C_COMPILER}
          CXX=${CMAKE_CXX_COMPILER}
          AR=${CMAKE_AR}
          CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER=${CMAKE_C_COMPILER}
          RUSTFLAGS=-Crelocation-model=pic
          "${HYMEMORY_CARGO}" build --manifest-path "${CMAKE_CURRENT_SOURCE_DIR}/Cargo.toml"
          --release ${_hymemory_cargo_flags}
  DEPENDS Cargo.toml Cargo.lock src/lib.rs
  WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  VERBATIM)
add_custom_target(hymemory_hf_tokenizer_build DEPENDS "${_hymemory_tokenizer_archive}")
add_library(hymemory_hf_tokenizer STATIC IMPORTED GLOBAL)
set_target_properties(hymemory_hf_tokenizer PROPERTIES IMPORTED_LOCATION "${_hymemory_tokenizer_archive}")
add_dependencies(hymemory_hf_tokenizer hymemory_hf_tokenizer_build)
find_package(Threads REQUIRED)
target_link_libraries(hymemory_hf_tokenizer INTERFACE Threads::Threads ${CMAKE_DL_LIBS})
if(UNIX)
  target_link_libraries(hymemory_hf_tokenizer INTERFACE m)
endif()
