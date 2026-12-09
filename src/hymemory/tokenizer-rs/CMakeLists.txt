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
# Cargo --frozen never downloads, so check before any compile that the locked
# crates.io packages were prepared. This only reads files and launches no
# process (the same check as the granite extension). A configured source
# replacement (Nix's vendored CARGO_HOME config, `cargo vendor`, a mirror) is
# trusted as is; cargo itself then reports anything it lacks.
if(NOT "$ENV{CARGO_HOME}" STREQUAL "")
  set(_hymemory_cargo_home "$ENV{CARGO_HOME}")
else()
  set(_hymemory_cargo_home "$ENV{HOME}/.cargo")
endif()
set(_hymemory_cargo_replaced FALSE)
if(NOT "$ENV{CARGO_SOURCE_CRATES_IO_REPLACE_WITH}" STREQUAL "")
  set(_hymemory_cargo_replaced TRUE)
endif()
# The configuration files cargo reads when run from this directory.
set(_hymemory_cargo_configs
  "${_hymemory_cargo_home}/config.toml" "${_hymemory_cargo_home}/config")
set(_hymemory_directory "${CMAKE_CURRENT_SOURCE_DIR}")
while(TRUE)
  list(APPEND _hymemory_cargo_configs
    "${_hymemory_directory}/.cargo/config.toml" "${_hymemory_directory}/.cargo/config")
  get_filename_component(_hymemory_parent "${_hymemory_directory}" DIRECTORY)
  if("${_hymemory_parent}" STREQUAL "" OR
     "${_hymemory_parent}" STREQUAL "${_hymemory_directory}")
    break()
  endif()
  set(_hymemory_directory "${_hymemory_parent}")
endwhile()
foreach(_hymemory_config IN LISTS _hymemory_cargo_configs)
  if(EXISTS "${_hymemory_config}" AND NOT IS_DIRECTORY "${_hymemory_config}")
    file(STRINGS "${_hymemory_config}" _hymemory_replace
      REGEX "^[ \t]*replace-with[ \t]*=")
    if(_hymemory_replace)
      set(_hymemory_cargo_replaced TRUE)
      break()
    endif()
  endif()
endforeach()
if(NOT _hymemory_cargo_replaced)
  # Each [[package]] lists name, version and, for crates.io, its source.
  file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/Cargo.lock" _hymemory_lock
    REGEX "^(name|version|source) = ")
  set(_hymemory_name "")
  set(_hymemory_version "")
  set(_hymemory_missing "")
  foreach(_hymemory_line IN LISTS _hymemory_lock)
    if(_hymemory_line MATCHES "^name = \"([^\"]+)\"$")
      set(_hymemory_name "${CMAKE_MATCH_1}")
      set(_hymemory_version "")
    elseif(_hymemory_line MATCHES "^version = \"([^\"]+)\"$")
      set(_hymemory_version "${CMAKE_MATCH_1}")
    elseif(_hymemory_line STREQUAL
             "source = \"registry+https://github.com/rust-lang/crates.io-index\""
           AND NOT "${_hymemory_name}" STREQUAL ""
           AND NOT "${_hymemory_version}" STREQUAL "")
      set(_hymemory_crate "${_hymemory_name}-${_hymemory_version}")
      file(GLOB _hymemory_found
        "${_hymemory_cargo_home}/registry/cache/*/${_hymemory_crate}.crate")
      if(NOT _hymemory_found)
        file(GLOB _hymemory_found
          "${_hymemory_cargo_home}/registry/src/*/${_hymemory_crate}/.cargo-ok")
      endif()
      if(NOT _hymemory_found)
        list(APPEND _hymemory_missing "${_hymemory_crate}")
      endif()
    endif()
  endforeach()
  list(LENGTH _hymemory_missing _hymemory_missing_count)
  if(_hymemory_missing_count GREATER 0)
    list(SUBLIST _hymemory_missing 0 10 _hymemory_shown)
    list(JOIN _hymemory_shown ", " _hymemory_shown)
    if(_hymemory_missing_count GREATER 10)
      string(APPEND _hymemory_shown ", ...")
    endif()
    message(FATAL_ERROR
      "hymemory: ${_hymemory_missing_count} crates.io packages locked in Cargo.lock "
      "are not prepared in ${_hymemory_cargo_home}/registry: ${_hymemory_shown}.\n"
      "The tokenizer builds offline by design (cargo --frozen). Prepare them "
      "once, from the extension's source directory (Cargo 1.78 or newer reads "
      "this version 4 lockfile):\n"
      "  RUSTC=${HYMEMORY_RUSTC} ${HYMEMORY_CARGO} fetch --locked "
      "--manifest-path src/hymemory/tokenizer-rs/Cargo.toml\n"
      "(this configure read ${CMAKE_CURRENT_SOURCE_DIR}/Cargo.lock), or "
      "configure a Cargo source replacement such as a vendored directory.")
  endif()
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
  COMMENT "Building the Hy-Memory tokenizer with cargo --frozen (offline; uses crates prepared by cargo fetch --locked or a vendored source)"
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
