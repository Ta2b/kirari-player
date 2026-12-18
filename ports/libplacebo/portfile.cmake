# libplacebo v7.387.0. The submodules the build needs (jinja, markupsafe, fast_float) are pinned to the
# commits this tag references; glad and Vulkan-Headers are not used here (OpenGL off, Vulkan registry provided
# by vulkan-headers).
vcpkg_from_git(
  OUT_SOURCE_PATH SOURCE_PATH
  URL https://github.com/haasn/libplacebo.git
  REF 275f7dea27924cdd34ab2e6c20e448b6bc4fab65
  FETCH_REF v7.387.0
  # Closed-loop presentation: swapchain creation flags and chain, VkPresentId2KHR and VkPresentTimingsInfoEXT
  # at presentation, current swapchain and recreations, QUEUE_FULL without a fence waited on forever. Without
  # present_flags or pl_vulkan_swapchain_submit, libplacebo behaves as before. The "recording" lock held from
  # taking the command to its submission, which the patch added on 7.360.1, is gone: upstream now submits
  # through CMD_BEGIN and CMD_SUBMIT, which hold that lock from end to end.
  PATCHES 0001-kirari-present-timing.patch
)

function(kirari_fetch_submodule dir url ref)
  vcpkg_from_git(OUT_SOURCE_PATH sub_path URL "${url}" REF "${ref}")
  file(REMOVE_RECURSE "${SOURCE_PATH}/3rdparty/${dir}")
  file(COPY "${sub_path}/" DESTINATION "${SOURCE_PATH}/3rdparty/${dir}")
endfunction()
kirari_fetch_submodule(jinja https://github.com/pallets/jinja.git 15206881c006c79667fe5154fe80c01c65410679)
kirari_fetch_submodule(markupsafe https://github.com/pallets/markupsafe.git 297fc8e356e6836a62087949245d09a28e9f1b13)
kirari_fetch_submodule(fast_float https://github.com/fastfloat/fast_float.git 97b54ca9e75f5303507699d27c6b4f4efe4641a1)

# On Windows, clang-cl instead of cl (clang-cl.cmake): vcpkg_configure_meson reads the compiler of this
# toolchain, for this port alone. Its <stdatomic.h> needs no flag.
if(VCPKG_TARGET_IS_WINDOWS)
  set(VCPKG_CHAINLOAD_TOOLCHAIN_FILE "${CMAKE_CURRENT_LIST_DIR}/clang-cl.cmake")
endif()

vcpkg_find_acquire_program(PYTHON3)
get_filename_component(PYTHON3_DIR "${PYTHON3}" DIRECTORY)
vcpkg_add_to_path("${PYTHON3_DIR}")

vcpkg_configure_meson(
  SOURCE_PATH "${SOURCE_PATH}"
  OPTIONS
    -Dvulkan=enabled
    -Dvk-proc-addr=disabled
    "-Dvulkan-registry=${CURRENT_INSTALLED_DIR}/share/vulkan/registry/vk.xml"
    -Dshaderc=enabled
    -Dglslang=disabled
    -Dlcms=enabled
    -Dopengl=disabled
    -Dd3d11=disabled
    -Dlibdovi=disabled
    -Dunwind=disabled
    -Dxxhash=disabled
    -Ddemos=false
    -Dtests=false
)
vcpkg_install_meson()
vcpkg_fixup_pkgconfig()
vcpkg_copy_pdbs()
vcpkg_install_copyright(FILE_LIST "${SOURCE_PATH}/LICENSE")
