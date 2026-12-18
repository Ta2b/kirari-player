# vulkan: Vulkan engine. compute/ is the compute base (context, memory, pipelines, execution) and the GLSL
# kernels of kernels/spec.h; backend/ is the backend loaded at run time (kirari_backend_vulkan), which also
# runs the networks imported by lower with the shaders of shaders/.
add_subdirectory(compute)
add_subdirectory(backend)
