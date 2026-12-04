# Parent: add_subdirectory(src/hymemory/tokenizer-rs), then link
# hymemory_hf_tokenizer together with tokenizer.cpp and gufo_ext_runtime.
# Cargo may fetch only the readable crate sources pinned by Cargo.lock.
# --locked rejects lockfile changes and Cargo verifies every crate checksum.
# Nix supplies a vendored source replacement and [net] offline=true, unchanged.
find_program(HYMEMORY_CARGO cargo REQUIRED)
find_program(HYMEMORY_RUSTC rustc REQUIRED)
set(_hymemory_cargo_dir "${CMAKE_CURRENT_BINARY_DIR}/cargo")
set(_hymemory_tokenizer_archive "${_hymemory_cargo_dir}/release/libhymemory_tokenizer.a")
set(_hymemory_cargo_flags --locked)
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
