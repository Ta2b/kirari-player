#pragma once
#include <filesystem>

#include <vulkan/vulkan.h>

void print_pipeline_stats(VkDevice device, VkPipeline pipeline, const std::filesystem::path& directory);
