// CPU compile/link-only proof against exact SlangPy wheel's exported Slang RHI C++ ABI.
// adopt() accepts REAL caller-owned Vulkan handles but is deliberately never executed by main().
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <slang-rhi.h>

using namespace rhi;

// Non-owning input contract: caller supplies VkInstance/PhysicalDevice/Device/Buffer
// and the expected queue, allocation size and state. No synthetic handle is dereferenced.
bool compile_adoption_path(NativeHandle instance, NativeHandle physical, NativeHandle device,
                           NativeHandle native_buffer, NativeHandle expected_queue, std::uint64_t bytes) {
    if(instance.type!=NativeHandleType::VkInstance || physical.type!=NativeHandleType::VkPhysicalDevice ||
       device.type!=NativeHandleType::VkDevice || native_buffer.type!=NativeHandleType::VkBuffer ||
       expected_queue.type!=NativeHandleType::VkQueue || bytes==0) return false;
    DeviceDesc d{};
    d.deviceType=DeviceType::Vulkan;
    d.existingDeviceHandles.handles[0]=instance;
    d.existingDeviceHandles.handles[1]=physical;
    d.existingDeviceHandles.handles[2]=device;
    auto adopted=getRHI()->createDevice(d);
    if(!adopted) return false;
    auto queue=adopted->getQueue(QueueType::Graphics);
    NativeHandle actual_queue{};
    if(!queue || SLANG_FAILED(queue->getNativeHandle(&actual_queue)) || actual_queue.type!=expected_queue.type ||
       actual_queue.value!=expected_queue.value) return false;
    BufferDesc b{};b.size=bytes;b.usage=BufferUsage::UnorderedAccess;b.defaultState=ResourceState::UnorderedAccess;
    ComPtr<IBuffer> wrapped;
    if(SLANG_FAILED(adopted->createBufferFromNativeHandle(native_buffer,b,wrapped.writeRef())) || !wrapped) return false;
    NativeHandle actual_buffer{};
    return SLANG_SUCCEEDED(wrapped->getNativeHandle(&actual_buffer)) && actual_buffer.type==native_buffer.type &&
           actual_buffer.value==native_buffer.value && wrapped->getDesc().size==bytes;
}

int main() {
    // Opaque descriptor-only sanity check, never passed to createDevice.
    DeviceDesc d{}; d.deviceType=DeviceType::Vulkan;
    d.existingDeviceHandles.handles[0]={NativeHandleType::VkInstance,0};
    d.existingDeviceHandles.handles[1]={NativeHandleType::VkPhysicalDevice,0};
    d.existingDeviceHandles.handles[2]={NativeHandleType::VkDevice,0};
    const BufferRange r{.offset=256,.size=1024};
    if(r.offset!=256 || r.size!=1024 || d.existingDeviceHandles.handles[2].type!=NativeHandleType::VkDevice)
        return 2;
    auto* singleton=getRHI();
    if(!singleton) return 3;
    // ABI integration smoke only: no getAdapter/createDevice/getQueue/dispatch.
    if(SLANG_FAILED(destroyRHI())) return 4;
    std::cout << "CPU PASS: exact exported RHI ABI, compiled real device/buffer wrapping path; no VkDevice created\n";
}
