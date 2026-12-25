# vk_compute tests on the system's Vulkan device (lavapipe in CI): each kernel against kernels/ref, replayed
# execution, timeline semaphores, the allocator and adoption. Without Vulkan, the tests that need it are
# skipped with their reason; those that open no device carry [no_device] and also run on Windows, whose runner
# has none.

# A dummy loader, built here and never stored in the repository: it opens but does not export
# vkGetInstanceProcAddr.
add_library(kirari_vk_compute_fake_loader SHARED fake_loader.cpp)
kirari_set_warnings(kirari_vk_compute_fake_loader)

kirari_add_unit_tests(vk_compute DEVICE
  SOURCES
    caps_test.cpp
    color_test.cpp
    context_test.cpp
    detect_test.cpp
    execution_test.cpp
    memory_test.cpp
    reaching_test.cpp
    recording_sets_test.cpp
    resample_test.cpp
    rife_test.cpp
    rig.cpp
    spirv_rounding_test.cpp
    storage_image.cpp
    transfer_kernel.cpp
    transfer_test.cpp
    warp_test.cpp
  DEPS kirari::kernels
  MAIN kirari_test_vulkan)

# The test kernels of the execution engine (transfer_kernel.h, reaching_test.cpp) and of the float16 rounding
# (spirv_rounding_test.cpp): the player does not ship them.
kirari_add_spirv(kirari_vk_compute_tests
  NAMESPACE kirari::gpu::vk::test_shaders
  SHADERS transfer.comp reaching.comp rounding.comp
  VARIANT f16
  DEFINES KIRARI_TENSOR_F16
  VARIANT_SHADERS transfer.comp)

target_compile_definitions(kirari_vk_compute_tests PRIVATE
  KIRARI_TEST_FAKE_VULKAN="$<TARGET_FILE:kirari_vk_compute_fake_loader>")
add_dependencies(kirari_vk_compute_tests kirari_vk_compute_fake_loader)
