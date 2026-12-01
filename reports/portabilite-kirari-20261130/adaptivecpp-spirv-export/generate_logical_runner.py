#!/usr/bin/env python3
"""Private logical ABI adapter from the already-qualified direct Vulkan loop.

No shader or production source modification. Only the device features and
parameter binding are adapted to the reflected two-SSBO + push8 interface.
"""
import hashlib
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
source = here / "pool_slang_direct.generated.cpp"
target = Path(sys.argv[1])
text = source.read_text()


def one(a, b):
    global text
    assert text.count(a) == 1, a[:80]
    text = text.replace(a, b)


one("// Generated CPU-only ABI adapter; exact original Slang SPIR-V, no source modification.",
    "// Generated logical descriptor adapter; exact AdaptiveCpp final IR, clspv without physical flag.")
one('static constexpr std::string_view entry="main";',
    'static constexpr std::string_view original_entry="_Z18__acpp_sscp_kernelIN7hipsycl4glue15__sscp_dispatch20ndrange_parallel_forIZ11launch_poolPKNS0_4sycl6detail9half_impl4halfEPS7_iiPN4dpct13queue_adapterEE3$_0Li3EEEEvRKT_";')
one("void open_bda(Device& g,bool native){", "void open_logical(Device& g){")
one("VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};VkPhysicalDeviceFeatures2 f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,&v12};vkGetPhysicalDeviceFeatures2(g.physical,&f);",
    "VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};VkPhysicalDeviceVulkan11Features v11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,&v12};VkPhysicalDeviceFeatures2 f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,&v11};vkGetPhysicalDeviceFeatures2(g.physical,&f);")
one('require(v12.bufferDeviceAddress&&f.features.shaderInt64&&f.features.shaderInt16,"exact shader Int64/Int16/physical addresses unsupported");\n  require(!native||v12.shaderFloat16,"native-half shader Float16 unsupported");',
    'require(f.features.shaderInt64&&f.features.shaderInt16&&v12.shaderFloat16&&v11.storageBuffer16BitAccess,"logical shader Int64/Int16/Float16/storage16 unsupported");')
one("maxPushConstantsSize>=24", "maxPushConstantsSize>=8")
one("v12={VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};v12.bufferDeviceAddress=VK_TRUE;v12.shaderFloat16=native?VK_TRUE:VK_FALSE;\n  f={VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,&v12};f.features.shaderInt64=VK_TRUE;f.features.shaderInt16=VK_TRUE;",
    "v12={VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};v12.bufferDeviceAddress=VK_FALSE;v12.shaderFloat16=VK_TRUE;\n  v11={VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,&v12};v11.storageBuffer16BitAccess=VK_TRUE;\n  f={VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,&v11};f.features.shaderInt64=VK_TRUE;f.features.shaderInt16=VK_TRUE;")
one('" UUID exact BDA+Int64+Int16 enabled, Float16="<<native<<", queue "',
    '" UUID exact BDA=OFF Int64+Int16+Float16+storage16 enabled, queue "')
start = text.index("VkDeviceAddress addressable(")
end = text.index("int main(")
assert start < end
text = text[:start] + "struct Push {std::uint32_t height,width;};\nstatic_assert(sizeof(Push)==8&&offsetof(Push,height)==0&&offsetof(Push,width)==4);\n\n" + text[end:]
one("pool-slang --authorized-owner slang SPV", "pool-logical --authorized-owner logical|main SPV")
one('require(std::string_view(argv[2])=="slang","shader variant");const bool native=true; ',
    'const auto mode=std::string_view(argv[2]);require(mode=="logical"||mode=="main","shader variant");const auto entry=mode=="main"?std::string_view{"main"}:original_entry; ')
one("Device gpu;open_bda(gpu,native);", "Device gpu;open_logical(gpu);")
one("Buffer x(d),y(d),hs(d),hr(d),hx(d),shape_dev(d),shape_host(d);x.create(gpu,xbytes,false);y.create(gpu,ybytes,false);hs.create(gpu,xbytes,true);hr.create(gpu,ybytes,true);hx.create(gpu,xbytes,true);shape_dev.create(gpu,32,false);shape_host.create(gpu,32,true);",
    "Buffer x(d),y(d),hs(d),hr(d),hx(d);x.create(gpu,xbytes,false);y.create(gpu,ybytes,false);hs.create(gpu,xbytes,true);hr.create(gpu,ybytes,true);hx.create(gpu,xbytes,true);const Push push{h,w};")
one("vkUnmapMemory(d,hs.memory);ck(vkMapMemory(d,shape_host.memory,0,32,0,&mapped));std::memcpy(mapped,shape.data(),32);vkUnmapMemory(d,shape_host.memory);", "vkUnmapMemory(d,hs.memory);")
one("const std::array<VkDescriptorSetLayoutBinding,3> bindings{{{0,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr},{1,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr},{2,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr}}};",
    "const std::array<VkDescriptorSetLayoutBinding,2> bindings{{{0,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr},{1,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr}}};")
one("si_layout.bindingCount=3", "si_layout.bindingCount=2")
one("VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,3}", "VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,2}")
one("const std::array<VkDescriptorBufferInfo,3> infos{{{x.buffer,guard,source.size()},{y.buffer,guard,oracle.size()},{shape_dev.buffer,0,32}}};",
    "const std::array<VkDescriptorBufferInfo,2> infos{{{x.buffer,guard,source.size()},{y.buffer,guard,oracle.size()}}};")
one("std::array<VkWriteDescriptorSet,3> writes{};for(U i=0;i<3;++i)", "std::array<VkWriteDescriptorSet,2> writes{};for(U i=0;i<2;++i)")
one("vkUpdateDescriptorSets(d,3,writes.data()", "vkUpdateDescriptorSets(d,2,writes.data()")
one("VkPipelineLayout layout{};VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};li.setLayoutCount=1;li.pSetLayouts=&set_layout;",
    "VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(Push)};VkPipelineLayout layout{};VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};li.setLayoutCount=1;li.pSetLayouts=&set_layout;li.pushConstantRangeCount=1;li.pPushConstantRanges=&range;")
one("const VkBufferCopy shape_copy{0,0,32};vkCmdCopyBuffer(c,shape_host.buffer,shape_dev.buffer,1,&shape_copy);", "")
one("vkCmdDispatch(c,(static_cast<U>(elements/2)+127)/128,1,1);", "vkCmdPushConstants(c,layout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(Push),&push);vkCmdDispatch(c,(w+15)/16,(h+15)/16,1);")
one('"CPU/SYCL oracle or BDA guards differ"', '"CPU/SYCL oracle or descriptor guards differ"')
assert "vkGetBufferDeviceAddress" not in text and "VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT" not in text
assert "bufferDeviceAddress=VK_FALSE" in text and "shape_dev" not in text
assert text.split("VkQueryPool queries{};")[1] == source.read_text().split("VkQueryPool queries{};")[1]
assert not target.exists()
target.write_text(text)
print("source", hashlib.sha256(source.read_bytes()).hexdigest(), "generated", hashlib.sha256(target.read_bytes()).hexdigest())
