gufo_extension_target(
  NAME gufo_hymemory
  SOURCES src/hymemory/provider.cpp
  LINK_LIBRARIES gufo_ext_runtime
)

gufo_extension_target(
  NAME gufo_hymemory_hip
  SOURCES
    src/hymemory/provider.cpp
    src/hymemory/model_files.cpp
    src/hymemory/tokenizer.cpp
    src/hymemory/session.cpp
    src/hymemory/runner.cpp
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core gufo_ext_hip hip::host roc::hipblas roc::hipblaslt
)
# The Gufo SDK's HIP build finds these ROCm CMake packages (find_package
# hip/hipblas/hipblaslt); the manifest's packages field names only pkg-config
# modules, so the imported targets are checked here at configure. A missing one
# would otherwise fail only at generate time, with a generic CMake error.
if(TARGET gufo_hymemory_hip)
  foreach(_hymemory_rocm IN ITEMS hip::host roc::hipblas roc::hipblaslt)
    if(NOT TARGET ${_hymemory_rocm})
      message(FATAL_ERROR "hymemory: gufo_hymemory_hip links ${_hymemory_rocm}, "
        "which this Gufo SDK did not provide. Install ROCm HIP, hipBLAS and "
        "hipBLASLt and use a Gufo SDK whose HIP build found them.")
    endif()
  endforeach()
endif()

gufo_extension_target(
  NAME hymemory_tokenizer_test
  SOURCES tests/tokenizer_test.cpp src/hymemory/tokenizer.cpp
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)
if(TARGET gufo_hymemory_hip OR TARGET hymemory_tokenizer_test)
  add_subdirectory("${GUFO_EXTENSION_BUILD_ROOT}/src/hymemory/tokenizer-rs"
                   "${CMAKE_CURRENT_BINARY_DIR}/tokenizer-rs")
endif()
if(TARGET gufo_hymemory_hip)
  target_link_libraries(gufo_hymemory_hip PRIVATE hymemory_hf_tokenizer)
  target_compile_definitions(gufo_hymemory_hip PRIVATE HYMEMORY_PROVIDER_RUNTIME=1)
  target_include_directories(gufo_hymemory_hip PRIVATE "${GUFO_EXTENSION_BUILD_ROOT}/src")
  set_target_properties(gufo_hymemory_hip PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED YES)
  gufo_extension_hip_sources(gufo_hymemory_hip
    SOURCES src/hymemory/native_ops.hip src/hymemory/text.hip)
endif()
if(TARGET hymemory_tokenizer_test)
  target_include_directories(hymemory_tokenizer_test PRIVATE "${GUFO_EXTENSION_BUILD_ROOT}/src")
  target_link_libraries(hymemory_tokenizer_test PRIVATE hymemory_hf_tokenizer)
  add_test(NAME hymemory.tokenizer COMMAND hymemory_tokenizer_test
    --from-env GUFO_HYMEMORY_MODEL "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/tokenizer.json")
  set_tests_properties(hymemory.tokenizer PROPERTIES LABELS "hymemory;cpu;tokenizer" SKIP_RETURN_CODE 77)
endif()

gufo_extension_target(
  NAME hymemory_model_contract_test
  SOURCES tests/model_contract_test.cpp src/hymemory/model_files.cpp
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)
if(TARGET hymemory_model_contract_test)
  target_include_directories(hymemory_model_contract_test PRIVATE "${GUFO_EXTENSION_BUILD_ROOT}/src")
  add_test(NAME hymemory.model_contract COMMAND hymemory_model_contract_test
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/config.json")
  set_tests_properties(hymemory.model_contract PROPERTIES LABELS "hymemory;cpu;metadata")
endif()

gufo_extension_target(
  NAME hymemory_session_test
  SOURCES tests/session_test.cpp
  LINK_LIBRARIES gufo_hymemory_hip gufo_ext_runtime gufo_ext_core gufo_ext_cache gufo_ext_hip hip::host
)
if(TARGET hymemory_session_test)
  target_include_directories(hymemory_session_test PRIVATE "${GUFO_EXTENSION_BUILD_ROOT}/src")
  add_test(NAME hymemory.session COMMAND hymemory_session_test)
  set_tests_properties(hymemory.session PROPERTIES LABELS "hymemory;gpu;cache;gfx1151" RESOURCE_LOCK hymemory_gpu)
endif()

gufo_extension_target(
  NAME hymemory_native_ops_test
  SOURCES tests/native_ops_test.cpp
  LINK_LIBRARIES gufo_hymemory_hip gufo_ext_runtime gufo_ext_core gufo_ext_hip hip::host
)
if(TARGET hymemory_native_ops_test)
  target_include_directories(hymemory_native_ops_test PRIVATE "${GUFO_EXTENSION_BUILD_ROOT}/src")
  add_test(NAME hymemory.native_ops COMMAND hymemory_native_ops_test
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/eager_attention_gfx1151.bf16")
  set_tests_properties(hymemory.native_ops PROPERTIES LABELS "hymemory;gpu;operators;gfx1151" RESOURCE_LOCK hymemory_gpu)
endif()

gufo_extension_target(
  NAME hymemory_launch_geometry_test
  SOURCES tests/launch_geometry_test.cpp
)
if(TARGET hymemory_launch_geometry_test)
  target_include_directories(hymemory_launch_geometry_test PRIVATE "${GUFO_EXTENSION_BUILD_ROOT}/src")
  add_test(NAME hymemory.launch_geometry COMMAND hymemory_launch_geometry_test)
  set_tests_properties(hymemory.launch_geometry PROPERTIES LABELS "hymemory;cpu;geometry")
endif()

gufo_extension_target(
  NAME hymemory_eval_probe
  SOURCES tools/eval_probe.cpp
  LINK_LIBRARIES gufo_hymemory_hip gufo_ext_runtime gufo_ext_core gufo_ext_hip hip::host
)
if(TARGET hymemory_eval_probe)
  target_include_directories(hymemory_eval_probe PRIVATE "${GUFO_EXTENSION_BUILD_ROOT}/src")
endif()

gufo_extension_target(
  NAME hymemory_pv_probe
  SOURCES tools/pv_probe.cpp
  LINK_LIBRARIES gufo_hymemory_hip gufo_ext_runtime gufo_ext_core gufo_ext_hip hip::host
)
if(TARGET hymemory_pv_probe)
  target_include_directories(hymemory_pv_probe PRIVATE "${GUFO_EXTENSION_BUILD_ROOT}/src")
endif()

gufo_extension_target(
  NAME hymemory_runner_probe
  SOURCES tools/runner_probe.cpp
  LINK_LIBRARIES gufo_hymemory_hip gufo_ext_runtime gufo_ext_core gufo_ext_cache gufo_ext_hip hip::host
)
if(TARGET hymemory_runner_probe)
  target_include_directories(hymemory_runner_probe PRIVATE "${GUFO_EXTENSION_BUILD_ROOT}/src")
endif()

install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE" "${GUFO_EXTENSION_BUILD_ROOT}/THIRD_PARTY_NOTICES.md"
  "${GUFO_EXTENSION_BUILD_ROOT}/third_party/pytorch-LICENSE"
  "${GUFO_EXTENSION_BUILD_ROOT}/third_party/RUST-LICENSES.txt"
  DESTINATION share/licenses/gufo/extensions/hymemory)
