# Support for the tests that create a Vulkan device (vk_compute, vk_backend, render): the validation layer
# according to KIRARI_TEST_VULKAN_VALIDATION, each error recorded under the test's name, and the Catch2 main
# that makes the executable fail if one remains. Object library: the main goes into the executable that links
# it (kirari_add_unit_tests ... MAIN kirari_test_vulkan).
add_library(kirari_test_vulkan OBJECT vulkan_validation.cpp vulkan_test_main.cpp)
target_include_directories(kirari_test_vulkan PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(kirari_test_vulkan PUBLIC kirari::core_types Catch2::Catch2)
kirari_set_warnings(kirari_test_vulkan)
