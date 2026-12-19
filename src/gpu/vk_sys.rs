//! Zero-dependency raw C-ABI Vulkan 1.3/1.4 and optional NVML bindings.
//!
//! Loads `vulkan-1.dll` (Windows) or `libvulkan.so.1` (Unix) dynamically via OS
//! loaders without adding any external crates or requesting validation/overlay layers.

#![allow(non_camel_case_types, non_snake_case)]

use std::ffi::{c_char, c_void, CStr};
use std::ptr;

pub type VkResult = i32;
pub type VkBool32 = u32;
pub type VkFlags = u32;
pub type VkDeviceSize = u64;
pub type VkDeviceAddress = u64;

pub type VkInstance = *mut c_void;
pub type VkPhysicalDevice = *mut c_void;
pub type VkDevice = *mut c_void;
pub type VkQueue = *mut c_void;
pub type VkCommandPool = *mut c_void;
pub type VkCommandBuffer = *mut c_void;
pub type VkBuffer = *mut c_void;
pub type VkDeviceMemory = *mut c_void;
pub type VkSemaphore = *mut c_void;
pub type VkFence = *mut c_void;
pub type VkQueryPool = *mut c_void;
pub type VkShaderModule = *mut c_void;
pub type VkPipelineCache = *mut c_void;
pub type VkPipelineLayout = *mut c_void;
pub type VkPipeline = *mut c_void;

pub const VK_TRUE: VkBool32 = 1;
pub const VK_FALSE: VkBool32 = 0;
pub const VK_SUCCESS: VkResult = 0;
pub const VK_INCOMPLETE: VkResult = 1;
pub const VK_WHOLE_SIZE: u64 = u64::MAX;

#[inline]
pub const fn vk_make_api_version(variant: u32, major: u32, minor: u32, patch: u32) -> u32 {
    (variant << 29) | (major << 22) | (minor << 12) | patch
}

pub const VK_API_VERSION_1_3: u32 = vk_make_api_version(0, 1, 3, 0);

// VkStructureType constants
pub const VK_STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
pub const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
pub const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
pub const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: u32 = 3;
pub const VK_STRUCTURE_TYPE_SUBMIT_INFO: u32 = 4;
pub const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: u32 = 5;
pub const VK_STRUCTURE_TYPE_FENCE_CREATE_INFO: u32 = 8;
pub const VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO: u32 = 9;
pub const VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO: u32 = 11;
pub const VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO: u32 = 12;
pub const VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: u32 = 16;
pub const VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO: u32 = 17;
pub const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
pub const VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
pub const VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
pub const VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: u32 = 39;
pub const VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
pub const VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
pub const VK_STRUCTURE_TYPE_MEMORY_BARRIER: u32 = 46;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES: u32 = 49;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES: u32 = 50;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES: u32 = 51;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES: u32 = 53;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES: u32 = 1000225000;
pub const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO: u32 =
    1000225001;
pub const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO: u32 = 1000060000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2: u32 = 1000059000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2: u32 = 1000059001;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2: u32 = 1000059006;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES: u32 = 1000071004;
pub const VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO: u32 = 1000207002;
pub const VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO: u32 = 1000207003;
pub const VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO: u32 = 1000207004;
pub const VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO: u32 = 1000244001;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT: u32 = 1000237000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR: u32 = 1000506000;
pub const VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR: u32 = 1000506001;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR: u32 = 1000181000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR: u32 =
    1000269000;
pub const VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR: u32 = 1000269001;
pub const VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR: u32 = 1000269002;
pub const VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR: u32 = 1000269003;
pub const VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR: u32 = 1000269004;
pub const VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR: u32 = 1000269005;

pub const VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR: VkFlags = 0x0000_0040;
pub const VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR: VkFlags = 0x0000_0080;
pub const VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT: VkFlags = 0x0000_0002;
pub const VK_MAX_DESCRIPTION_SIZE: usize = 256;

pub const VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR: u32 = 0;
pub const VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR: u32 = 1;
pub const VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR: u32 = 2;
pub const VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR: u32 = 3;

// VkComponentTypeKHR (VK_KHR_cooperative_matrix)
pub const VK_COMPONENT_TYPE_FLOAT16_KHR: u32 = 0;
pub const VK_COMPONENT_TYPE_FLOAT32_KHR: u32 = 1;
pub const VK_COMPONENT_TYPE_SINT8_KHR: u32 = 3;
pub const VK_COMPONENT_TYPE_SINT32_KHR: u32 = 5;

// VkScopeKHR
pub const VK_SCOPE_SUBGROUP_KHR: u32 = 3;

// Queue flags
pub const VK_QUEUE_GRAPHICS_BIT: VkFlags = 0x0000_0001;
pub const VK_QUEUE_COMPUTE_BIT: VkFlags = 0x0000_0002;
pub const VK_QUEUE_TRANSFER_BIT: VkFlags = 0x0000_0004;

// Physical device types
pub const VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: u32 = 2;
pub const VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: u32 = 1;

// Memory property flags
pub const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: VkFlags = 0x0000_0001;
pub const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: VkFlags = 0x0000_0002;
pub const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: VkFlags = 0x0000_0004;
pub const VK_MEMORY_PROPERTY_HOST_CACHED_BIT: VkFlags = 0x0000_0008;
pub const VK_MEMORY_HEAP_DEVICE_LOCAL_BIT: VkFlags = 0x0000_0001;

// Memory allocate flags
pub const VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT: VkFlags = 0x0000_0002;

// Buffer usage flags
pub const VK_BUFFER_USAGE_TRANSFER_SRC_BIT: VkFlags = 0x0000_0001;
pub const VK_BUFFER_USAGE_TRANSFER_DST_BIT: VkFlags = 0x0000_0002;
pub const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: VkFlags = 0x0000_0020;
pub const VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT: VkFlags = 0x0002_0000;

// Sharing modes
pub const VK_SHARING_MODE_EXCLUSIVE: u32 = 0;
pub const VK_SHARING_MODE_CONCURRENT: u32 = 1;

// Shader stage / pipeline / command flags
pub const VK_SHADER_STAGE_COMPUTE_BIT: VkFlags = 0x0000_0020;
pub const VK_SUBGROUP_FEATURE_BASIC_BIT: VkFlags = 0x0000_0001;
pub const VK_SUBGROUP_FEATURE_ARITHMETIC_BIT: VkFlags = 0x0000_0004;
pub const VK_SUBGROUP_FEATURE_SHUFFLE_BIT: VkFlags = 0x0000_0010;
pub const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
pub const VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT: VkFlags = 0x0000_0001;
pub const VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT: VkFlags = 0x0000_0800;
pub const VK_PIPELINE_STAGE_TRANSFER_BIT: VkFlags = 0x0000_1000;
pub const VK_PIPELINE_STAGE_HOST_BIT: VkFlags = 0x0000_4000;

// Access flags
pub const VK_ACCESS_SHADER_READ_BIT: VkFlags = 0x0000_0020;
pub const VK_ACCESS_SHADER_WRITE_BIT: VkFlags = 0x0000_0040;
pub const VK_ACCESS_TRANSFER_READ_BIT: VkFlags = 0x0000_0800;
pub const VK_ACCESS_TRANSFER_WRITE_BIT: VkFlags = 0x0000_1000;
pub const VK_ACCESS_HOST_READ_BIT: VkFlags = 0x0000_2000;

// Command pool & buffer flags
pub const VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: VkFlags = 0x0000_0002;
pub const VK_COMMAND_BUFFER_LEVEL_PRIMARY: u32 = 0;
pub const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: VkFlags = 0x0000_0001;

// Semaphore & query flags
pub const VK_SEMAPHORE_TYPE_TIMELINE: u32 = 1;
pub const VK_QUERY_TYPE_TIMESTAMP: u32 = 2;
pub const VK_QUERY_RESULT_64_BIT: VkFlags = 0x0000_0001;
pub const VK_QUERY_RESULT_WAIT_BIT: VkFlags = 0x0000_0002;

#[repr(C)]
pub struct VkApplicationInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub pApplicationName: *const c_char,
    pub applicationVersion: u32,
    pub pEngineName: *const c_char,
    pub engineVersion: u32,
    pub apiVersion: u32,
}

#[repr(C)]
pub struct VkInstanceCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub pApplicationInfo: *const VkApplicationInfo,
    pub enabledLayerCount: u32,
    pub ppEnabledLayerNames: *const *const c_char,
    pub enabledExtensionCount: u32,
    pub ppEnabledExtensionNames: *const *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkExtensionProperties {
    pub extensionName: [c_char; 256],
    pub specVersion: u32,
}

impl Default for VkExtensionProperties {
    fn default() -> Self {
        Self {
            extensionName: [0; 256],
            specVersion: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkExtent3D {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkQueueFamilyProperties {
    pub queueFlags: VkFlags,
    pub queueCount: u32,
    pub timestampValidBits: u32,
    pub minImageTransferGranularity: VkExtent3D,
}

impl Default for VkQueueFamilyProperties {
    fn default() -> Self {
        Self {
            queueFlags: 0,
            queueCount: 0,
            timestampValidBits: 0,
            minImageTransferGranularity: VkExtent3D {
                width: 0,
                height: 0,
                depth: 0,
            },
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VkMemoryType {
    pub propertyFlags: VkFlags,
    pub heapIndex: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VkMemoryHeap {
    pub size: VkDeviceSize,
    pub flags: VkFlags,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPhysicalDeviceMemoryProperties {
    pub memoryTypeCount: u32,
    pub memoryTypes: [VkMemoryType; 32],
    pub memoryHeapCount: u32,
    pub memoryHeaps: [VkMemoryHeap; 16],
}

impl Default for VkPhysicalDeviceMemoryProperties {
    fn default() -> Self {
        Self {
            memoryTypeCount: 0,
            memoryTypes: [VkMemoryType::default(); 32],
            memoryHeapCount: 0,
            memoryHeaps: [VkMemoryHeap::default(); 16],
        }
    }
}

#[repr(C)]
pub struct VkPhysicalDeviceMemoryProperties2 {
    pub sType: u32,
    pub pNext: *mut c_void,
    pub memoryProperties: VkPhysicalDeviceMemoryProperties,
}

#[repr(C)]
pub struct VkPhysicalDeviceMemoryBudgetPropertiesEXT {
    pub sType: u32,
    pub pNext: *mut c_void,
    pub heapBudget: [VkDeviceSize; 16],
    pub heapUsage: [VkDeviceSize; 16],
}

impl Default for VkPhysicalDeviceMemoryBudgetPropertiesEXT {
    fn default() -> Self {
        Self {
            sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT,
            pNext: ptr::null_mut(),
            heapBudget: [0; 16],
            heapUsage: [0; 16],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPhysicalDevicePropertiesRaw {
    pub apiVersion: u32,
    pub driverVersion: u32,
    pub vendorID: u32,
    pub deviceID: u32,
    pub deviceType: u32,
    pub deviceName: [c_char; 256],
    pub pipelineCacheUUID: [u8; 16],
    pub limits_and_sparse: [u8; 532], // exact remainder of VkPhysicalDeviceProperties (total 824 B)
}

impl VkPhysicalDevicePropertiesRaw {
    pub fn device_name_string(&self) -> String {
        // SAFETY: `self.deviceName` is a `[c_char; 256]` array owned by `self`.
        let bytes = unsafe {
            std::slice::from_raw_parts(
                self.deviceName.as_ptr() as *const u8,
                self.deviceName.len(),
            )
        };
        CStr::from_bytes_until_nul(bytes)
            .map(|cs| cs.to_string_lossy().into_owned())
            .unwrap_or_else(|_| String::from_utf8_lossy(bytes).into_owned())
    }

    #[inline]
    fn read_u32_at_total_offset(&self, offset: usize) -> u32 {
        let base = offset.saturating_sub(292);
        let mut b = [0u8; 4];
        b.copy_from_slice(&self.limits_and_sparse[base..base + 4]);
        u32::from_le_bytes(b)
    }

    #[inline]
    fn read_f32_at_total_offset(&self, offset: usize) -> f32 {
        let base = offset.saturating_sub(292);
        let mut b = [0u8; 4];
        b.copy_from_slice(&self.limits_and_sparse[base..base + 4]);
        f32::from_le_bytes(b)
    }

    #[inline]
    pub fn max_compute_shared_memory_size(&self) -> u32 {
        self.read_u32_at_total_offset(512)
    }

    #[inline]
    pub fn timestamp_period_ns(&self) -> f32 {
        self.read_f32_at_total_offset(720)
    }
}

impl Default for VkPhysicalDevicePropertiesRaw {
    fn default() -> Self {
        Self {
            apiVersion: 0,
            driverVersion: 0,
            vendorID: 0,
            deviceID: 0,
            deviceType: 0,
            deviceName: [0; 256],
            pipelineCacheUUID: [0; 16],
            limits_and_sparse: [0; 532],
        }
    }
}

#[repr(C)]
pub struct VkPhysicalDeviceProperties2 {
    pub sType: u32,
    pub pNext: *mut c_void,
    pub properties: VkPhysicalDevicePropertiesRaw,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPhysicalDeviceIDProperties {
    pub sType: u32,
    pub pNext: *mut c_void,
    pub deviceUUID: [u8; 16],
    pub driverUUID: [u8; 16],
    pub deviceLUID: [u8; 8],
    pub deviceNodeMask: u32,
    pub deviceLUIDValid: VkBool32,
}

impl Default for VkPhysicalDeviceIDProperties {
    fn default() -> Self {
        Self {
            sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES,
            pNext: ptr::null_mut(),
            deviceUUID: [0; 16],
            driverUUID: [0; 16],
            deviceLUID: [0; 8],
            deviceNodeMask: 0,
            deviceLUIDValid: 0,
        }
    }
}

#[repr(C)]
pub struct VkPhysicalDeviceVulkan11Properties {
    pub sType: u32,
    pub pNext: *mut c_void,
    pub deviceUUID: [u8; 16],
    pub driverUUID: [u8; 16],
    pub deviceLUID: [u8; 8],
    pub deviceNodeMask: u32,
    pub deviceLUIDValid: VkBool32,
    pub subgroupSize: u32,
    pub subgroupSupportedStages: VkFlags,
    pub subgroupSupportedOperations: VkFlags,
    pub subgroupQuadOperationsInAllStages: VkBool32,
    pub pointClippingBehavior: u32,
    pub maxMultiviewViewCount: u32,
    pub maxMultiviewInstanceIndex: u32,
    pub protectedNoFault: VkBool32,
    pub maxPerSetDescriptors: u32,
    pub maxMemoryAllocationSize: VkDeviceSize,
}

impl Default for VkPhysicalDeviceVulkan11Properties {
    fn default() -> Self {
        Self {
            sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES,
            pNext: ptr::null_mut(),
            deviceUUID: [0; 16],
            driverUUID: [0; 16],
            deviceLUID: [0; 8],
            deviceNodeMask: 0,
            deviceLUIDValid: 0,
            subgroupSize: 0,
            subgroupSupportedStages: 0,
            subgroupSupportedOperations: 0,
            subgroupQuadOperationsInAllStages: 0,
            pointClippingBehavior: 0,
            maxMultiviewViewCount: 0,
            maxMultiviewInstanceIndex: 0,
            protectedNoFault: 0,
            maxPerSetDescriptors: 0,
            maxMemoryAllocationSize: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPhysicalDeviceFeatures {
    pub words: [VkBool32; 55],
}

impl Default for VkPhysicalDeviceFeatures {
    fn default() -> Self {
        Self { words: [0; 55] }
    }
}

impl VkPhysicalDeviceFeatures {
    pub fn set_shader_int64(&mut self, v: bool) {
        self.words[40] = if v { VK_TRUE } else { VK_FALSE };
    }
    pub fn set_shader_int16(&mut self, v: bool) {
        self.words[41] = if v { VK_TRUE } else { VK_FALSE };
    }
    pub fn shader_int64(&self) -> bool {
        self.words[40] != 0
    }
    pub fn shader_int16(&self) -> bool {
        self.words[41] != 0
    }
}

#[repr(C)]
pub struct VkPhysicalDeviceFeatures2 {
    pub sType: u32,
    pub pNext: *mut c_void,
    pub features: VkPhysicalDeviceFeatures,
}

#[repr(C)]
pub struct VkPhysicalDeviceVulkan12Features {
    pub sType: u32,
    pub pNext: *mut c_void,
    pub samplerMirrorClampToEdge: VkBool32,
    pub drawIndirectCount: VkBool32,
    pub storageBuffer8BitAccess: VkBool32,
    pub uniformAndStorageBuffer8BitAccess: VkBool32,
    pub storagePushConstant8: VkBool32,
    pub shaderBufferInt64Atomics: VkBool32,
    pub shaderSharedInt64Atomics: VkBool32,
    pub shaderFloat16: VkBool32,
    pub shaderInt8: VkBool32,
    pub descriptorIndexing: VkBool32,
    pub shaderInputAttachmentArrayDynamicIndexing: VkBool32,
    pub shaderUniformTexelBufferArrayDynamicIndexing: VkBool32,
    pub shaderStorageTexelBufferArrayDynamicIndexing: VkBool32,
    pub shaderUniformBufferArrayNonUniformIndexing: VkBool32,
    pub shaderSampledImageArrayNonUniformIndexing: VkBool32,
    pub shaderStorageBufferArrayNonUniformIndexing: VkBool32,
    pub shaderStorageImageArrayNonUniformIndexing: VkBool32,
    pub shaderInputAttachmentArrayNonUniformIndexing: VkBool32,
    pub shaderUniformTexelBufferArrayNonUniformIndexing: VkBool32,
    pub shaderStorageTexelBufferArrayNonUniformIndexing: VkBool32,
    pub descriptorBindingUniformBufferUpdateAfterBind: VkBool32,
    pub descriptorBindingSampledImageUpdateAfterBind: VkBool32,
    pub descriptorBindingStorageImageUpdateAfterBind: VkBool32,
    pub descriptorBindingStorageBufferUpdateAfterBind: VkBool32,
    pub descriptorBindingUniformTexelBufferUpdateAfterBind: VkBool32,
    pub descriptorBindingStorageTexelBufferUpdateAfterBind: VkBool32,
    pub descriptorBindingUpdateUnusedWhilePending: VkBool32,
    pub descriptorBindingPartiallyBound: VkBool32,
    pub descriptorBindingVariableDescriptorCount: VkBool32,
    pub runtimeDescriptorArray: VkBool32,
    pub samplerFilterMinmax: VkBool32,
    pub scalarBlockLayout: VkBool32,
    pub imagelessFramebuffer: VkBool32,
    pub uniformBufferStandardLayout: VkBool32,
    pub shaderSubgroupExtendedTypes: VkBool32,
    pub separateDepthStencilLayouts: VkBool32,
    pub hostQueryReset: VkBool32,
    pub timelineSemaphore: VkBool32,
    pub bufferDeviceAddress: VkBool32,
    pub bufferDeviceAddressCaptureReplay: VkBool32,
    pub bufferDeviceAddressMultiDevice: VkBool32,
    pub vulkanMemoryModel: VkBool32,
    pub vulkanMemoryModelDeviceScope: VkBool32,
    pub vulkanMemoryModelAvailabilityVisibilityChains: VkBool32,
    pub shaderOutputViewportIndex: VkBool32,
    pub shaderOutputLayer: VkBool32,
    pub subgroupBroadcastDynamicId: VkBool32,
}

impl Default for VkPhysicalDeviceVulkan12Features {
    fn default() -> Self {
        // SAFETY: POD struct of integers/null pointers.
        let mut s: Self = unsafe { std::mem::zeroed() };
        s.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        s
    }
}

#[repr(C)]
pub struct VkPhysicalDeviceVulkan13Features {
    pub sType: u32,
    pub pNext: *mut c_void,
    pub robustImageAccess: VkBool32,
    pub inlineUniformBlock: VkBool32,
    pub descriptorBindingInlineUniformBlockUpdateAfterBind: VkBool32,
    pub pipelineCreationCacheControl: VkBool32,
    pub privateData: VkBool32,
    pub shaderDemoteToHelperInvocation: VkBool32,
    pub shaderTerminateInvocation: VkBool32,
    pub subgroupSizeControl: VkBool32,
    pub computeFullSubgroups: VkBool32,
    pub synchronization2: VkBool32,
    pub textureCompressionASTC_HDR: VkBool32,
    pub shaderZeroInitializeWorkgroupMemory: VkBool32,
    pub dynamicRendering: VkBool32,
    pub shaderIntegerDotProduct: VkBool32,
    pub maintenance4: VkBool32,
}

impl Default for VkPhysicalDeviceVulkan13Features {
    fn default() -> Self {
        // SAFETY: POD struct of integers/null pointers.
        let mut s: Self = unsafe { std::mem::zeroed() };
        s.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        s
    }
}

#[repr(C)]
pub struct VkPhysicalDeviceSubgroupSizeControlProperties {
    pub sType: u32,
    pub pNext: *mut c_void,
    pub minSubgroupSize: u32,
    pub maxSubgroupSize: u32,
    pub maxComputeWorkgroupSubgroups: u32,
    pub requiredSubgroupSizeStages: VkFlags,
}

impl Default for VkPhysicalDeviceSubgroupSizeControlProperties {
    fn default() -> Self {
        Self {
            sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES,
            pNext: ptr::null_mut(),
            minSubgroupSize: 0,
            maxSubgroupSize: 0,
            maxComputeWorkgroupSubgroups: 0,
            requiredSubgroupSizeStages: 0,
        }
    }
}

#[repr(C)]
pub struct VkPipelineShaderStageRequiredSubgroupSizeCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub requiredSubgroupSize: u32,
}

#[repr(C)]
pub struct VkPhysicalDeviceVulkan11Features {
    pub sType: u32,
    pub pNext: *mut c_void,
    pub storageBuffer16BitAccess: VkBool32,
    pub uniformAndStorageBuffer16BitAccess: VkBool32,
    pub storagePushConstant16: VkBool32,
    pub storageInputOutput16: VkBool32,
    pub multiview: VkBool32,
    pub multiviewGeometryShader: VkBool32,
    pub multiviewTessellationShader: VkBool32,
    pub variablePointersStorageBuffer: VkBool32,
    pub variablePointers: VkBool32,
    pub protectedMemory: VkBool32,
    pub samplerYcbcrConversion: VkBool32,
    pub shaderDrawParameters: VkBool32,
}

impl Default for VkPhysicalDeviceVulkan11Features {
    fn default() -> Self {
        // SAFETY: POD struct of integers/null pointers.
        let mut s: Self = unsafe { std::mem::zeroed() };
        s.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        s
    }
}

#[repr(C)]
pub struct VkPhysicalDeviceCooperativeMatrixFeaturesKHR {
    pub sType: u32,
    pub pNext: *mut c_void,
    pub cooperativeMatrix: VkBool32,
    pub cooperativeMatrixRobustBufferAccess: VkBool32,
}

impl Default for VkPhysicalDeviceCooperativeMatrixFeaturesKHR {
    fn default() -> Self {
        Self {
            sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
            pNext: ptr::null_mut(),
            cooperativeMatrix: 0,
            cooperativeMatrixRobustBufferAccess: 0,
        }
    }
}

#[repr(C)]
pub struct VkPhysicalDeviceShaderClockFeaturesKHR {
    pub sType: u32,
    pub pNext: *mut c_void,
    pub shaderSubgroupClock: VkBool32,
    pub shaderDeviceClock: VkBool32,
}

impl Default for VkPhysicalDeviceShaderClockFeaturesKHR {
    fn default() -> Self {
        Self {
            sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR,
            pNext: ptr::null_mut(),
            shaderSubgroupClock: 0,
            shaderDeviceClock: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkCooperativeMatrixPropertiesKHR {
    pub sType: u32,
    pub pNext: *mut c_void,
    pub MSize: u32,
    pub NSize: u32,
    pub KSize: u32,
    pub AType: u32,
    pub BType: u32,
    pub CType: u32,
    pub ResultType: u32,
    pub saturatingAccumulation: VkBool32,
    pub scope: u32,
}

impl Default for VkCooperativeMatrixPropertiesKHR {
    fn default() -> Self {
        Self {
            sType: VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR,
            pNext: ptr::null_mut(),
            MSize: 0,
            NSize: 0,
            KSize: 0,
            AType: 0,
            BType: 0,
            CType: 0,
            ResultType: 0,
            saturatingAccumulation: 0,
            scope: 0,
        }
    }
}

#[inline]
pub fn c_char_buf_to_string(buf: &[c_char; VK_MAX_DESCRIPTION_SIZE]) -> String {
    // SAFETY: fixed-size NUL-terminated buffer returned by Vulkan driver (or zero-initialized).
    unsafe {
        let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
        let bytes = std::slice::from_raw_parts(buf.as_ptr() as *const u8, len);
        String::from_utf8_lossy(bytes).into_owned()
    }
}

#[repr(C)]
pub struct VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR {
    pub sType: u32,
    pub pNext: *mut c_void,
    pub pipelineExecutableInfo: VkBool32,
}

impl Default for VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR {
    fn default() -> Self {
        Self {
            sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR,
            pNext: ptr::null_mut(),
            pipelineExecutableInfo: 0,
        }
    }
}

#[repr(C)]
pub struct VkPipelineInfoKHR {
    pub sType: u32,
    pub pNext: *const c_void,
    pub pipeline: VkPipeline,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPipelineExecutablePropertiesKHR {
    pub sType: u32,
    pub pNext: *mut c_void,
    pub stages: VkFlags,
    pub name: [c_char; VK_MAX_DESCRIPTION_SIZE],
    pub description: [c_char; VK_MAX_DESCRIPTION_SIZE],
    pub subgroupSize: u32,
}

impl Default for VkPipelineExecutablePropertiesKHR {
    fn default() -> Self {
        Self {
            sType: VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR,
            pNext: ptr::null_mut(),
            stages: 0,
            name: [0; VK_MAX_DESCRIPTION_SIZE],
            description: [0; VK_MAX_DESCRIPTION_SIZE],
            subgroupSize: 0,
        }
    }
}

impl VkPipelineExecutablePropertiesKHR {
    pub fn name_string(&self) -> String {
        c_char_buf_to_string(&self.name)
    }
    pub fn description_string(&self) -> String {
        c_char_buf_to_string(&self.description)
    }
}

#[repr(C)]
pub struct VkPipelineExecutableInfoKHR {
    pub sType: u32,
    pub pNext: *const c_void,
    pub pipeline: VkPipeline,
    pub executableIndex: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union VkPipelineExecutableStatisticValueKHR {
    pub b32: VkBool32,
    pub i64: i64,
    pub u64: u64,
    pub f64: f64,
}

impl Default for VkPipelineExecutableStatisticValueKHR {
    fn default() -> Self {
        Self { u64: 0 }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPipelineExecutableStatisticKHR {
    pub sType: u32,
    pub pNext: *mut c_void,
    pub name: [c_char; VK_MAX_DESCRIPTION_SIZE],
    pub description: [c_char; VK_MAX_DESCRIPTION_SIZE],
    pub format: u32,
    pub value: VkPipelineExecutableStatisticValueKHR,
}

impl Default for VkPipelineExecutableStatisticKHR {
    fn default() -> Self {
        Self {
            sType: VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR,
            pNext: ptr::null_mut(),
            name: [0; VK_MAX_DESCRIPTION_SIZE],
            description: [0; VK_MAX_DESCRIPTION_SIZE],
            format: 0,
            value: VkPipelineExecutableStatisticValueKHR::default(),
        }
    }
}

impl VkPipelineExecutableStatisticKHR {
    pub fn name_string(&self) -> String {
        c_char_buf_to_string(&self.name)
    }
    pub fn description_string(&self) -> String {
        c_char_buf_to_string(&self.description)
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPipelineExecutableInternalRepresentationKHR {
    pub sType: u32,
    pub pNext: *mut c_void,
    pub name: [c_char; VK_MAX_DESCRIPTION_SIZE],
    pub description: [c_char; VK_MAX_DESCRIPTION_SIZE],
    pub isText: VkBool32,
    pub dataSize: usize,
    pub pData: *mut c_void,
}

impl Default for VkPipelineExecutableInternalRepresentationKHR {
    fn default() -> Self {
        Self {
            sType: VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR,
            pNext: ptr::null_mut(),
            name: [0; VK_MAX_DESCRIPTION_SIZE],
            description: [0; VK_MAX_DESCRIPTION_SIZE],
            isText: 0,
            dataSize: 0,
            pData: ptr::null_mut(),
        }
    }
}

impl VkPipelineExecutableInternalRepresentationKHR {
    pub fn name_string(&self) -> String {
        c_char_buf_to_string(&self.name)
    }
    pub fn description_string(&self) -> String {
        c_char_buf_to_string(&self.description)
    }
}

#[repr(C)]
pub struct VkDeviceQueueCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub queueFamilyIndex: u32,
    pub queueCount: u32,
    pub pQueuePriorities: *const f32,
}

#[repr(C)]
pub struct VkDeviceCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub queueCreateInfoCount: u32,
    pub pQueueCreateInfos: *const VkDeviceQueueCreateInfo,
    pub enabledLayerCount: u32,
    pub ppEnabledLayerNames: *const *const c_char,
    pub enabledExtensionCount: u32,
    pub ppEnabledExtensionNames: *const *const c_char,
    pub pEnabledFeatures: *const VkPhysicalDeviceFeatures,
}

#[repr(C)]
pub struct VkCommandPoolCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub queueFamilyIndex: u32,
}

#[repr(C)]
pub struct VkCommandBufferAllocateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub commandPool: VkCommandPool,
    pub level: u32,
    pub commandBufferCount: u32,
}

#[repr(C)]
pub struct VkCommandBufferBeginInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub pInheritanceInfo: *const c_void,
}

#[repr(C)]
pub struct VkBufferCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub size: VkDeviceSize,
    pub usage: VkFlags,
    pub sharingMode: u32,
    pub queueFamilyIndexCount: u32,
    pub pQueueFamilyIndices: *const u32,
}

#[repr(C)]
#[derive(Default)]
pub struct VkMemoryRequirements {
    pub size: VkDeviceSize,
    pub alignment: VkDeviceSize,
    pub memoryTypeBits: u32,
}

#[repr(C)]
pub struct VkMemoryAllocateFlagsInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub deviceMask: u32,
}

#[repr(C)]
pub struct VkMemoryAllocateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub allocationSize: VkDeviceSize,
    pub memoryTypeIndex: u32,
}

#[repr(C)]
pub struct VkBufferDeviceAddressInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub buffer: VkBuffer,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkBufferCopy {
    pub srcOffset: VkDeviceSize,
    pub dstOffset: VkDeviceSize,
    pub size: VkDeviceSize,
}

#[repr(C)]
pub struct VkMemoryBarrier {
    pub sType: u32,
    pub pNext: *const c_void,
    pub srcAccessMask: VkFlags,
    pub dstAccessMask: VkFlags,
}

#[repr(C)]
pub struct VkSemaphoreTypeCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub semaphoreType: u32,
    pub initialValue: u64,
}

#[repr(C)]
pub struct VkSemaphoreCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
}

#[repr(C)]
pub struct VkTimelineSemaphoreSubmitInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub waitSemaphoreValueCount: u32,
    pub pWaitSemaphoreValues: *const u64,
    pub signalSemaphoreValueCount: u32,
    pub pSignalSemaphoreValues: *const u64,
}

#[repr(C)]
pub struct VkSemaphoreWaitInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub semaphoreCount: u32,
    pub pSemaphores: *const VkSemaphore,
    pub pValues: *const u64,
}

#[repr(C)]
pub struct VkSubmitInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub waitSemaphoreCount: u32,
    pub pWaitSemaphores: *const VkSemaphore,
    pub pWaitDstStageMask: *const VkFlags,
    pub commandBufferCount: u32,
    pub pCommandBuffers: *const VkCommandBuffer,
    pub signalSemaphoreCount: u32,
    pub pSignalSemaphores: *const VkSemaphore,
}

#[repr(C)]
pub struct VkFenceCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
}

#[repr(C)]
pub struct VkQueryPoolCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub queryType: u32,
    pub queryCount: u32,
    pub pipelineStatistics: VkFlags,
}

#[repr(C)]
pub struct VkShaderModuleCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub codeSize: usize,
    pub pCode: *const u32,
}

#[repr(C)]
pub struct VkPushConstantRange {
    pub stageFlags: VkFlags,
    pub offset: u32,
    pub size: u32,
}

#[repr(C)]
pub struct VkPipelineLayoutCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub setLayoutCount: u32,
    pub pSetLayouts: *const c_void,
    pub pushConstantRangeCount: u32,
    pub pPushConstantRanges: *const VkPushConstantRange,
}

#[repr(C)]
pub struct VkPipelineCacheCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub initialDataSize: usize,
    pub pInitialData: *const c_void,
}

#[repr(C)]
pub struct VkPipelineShaderStageCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub stage: VkFlags,
    pub module: VkShaderModule,
    pub pName: *const c_char,
    pub pSpecializationInfo: *const c_void,
}

#[repr(C)]
pub struct VkComputePipelineCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub stage: VkPipelineShaderStageCreateInfo,
    pub layout: VkPipelineLayout,
    pub basePipelineHandle: VkPipeline,
    pub basePipelineIndex: i32,
}

// Function pointer typedefs
pub type PfnVkGetInstanceProcAddr =
    unsafe extern "system" fn(instance: VkInstance, pName: *const c_char) -> *const c_void;
pub type PfnVkGetDeviceProcAddr =
    unsafe extern "system" fn(device: VkDevice, pName: *const c_char) -> *const c_void;
pub type PfnVkCreateInstance = unsafe extern "system" fn(
    pCreateInfo: *const VkInstanceCreateInfo,
    pAllocator: *const c_void,
    pInstance: *mut VkInstance,
) -> VkResult;
pub type PfnVkDestroyInstance =
    unsafe extern "system" fn(instance: VkInstance, pAllocator: *const c_void);
pub type PfnVkEnumeratePhysicalDevices = unsafe extern "system" fn(
    instance: VkInstance,
    pPhysicalDeviceCount: *mut u32,
    pPhysicalDevices: *mut VkPhysicalDevice,
) -> VkResult;
pub type PfnVkEnumerateDeviceExtensionProperties = unsafe extern "system" fn(
    physicalDevice: VkPhysicalDevice,
    pLayerName: *const c_char,
    pPropertyCount: *mut u32,
    pProperties: *mut VkExtensionProperties,
) -> VkResult;
pub type PfnVkGetPhysicalDeviceProperties2 = unsafe extern "system" fn(
    physicalDevice: VkPhysicalDevice,
    pProperties: *mut VkPhysicalDeviceProperties2,
);
pub type PfnVkGetPhysicalDeviceFeatures2 = unsafe extern "system" fn(
    physicalDevice: VkPhysicalDevice,
    pFeatures: *mut VkPhysicalDeviceFeatures2,
);
pub type PfnVkGetPhysicalDeviceMemoryProperties2 = unsafe extern "system" fn(
    physicalDevice: VkPhysicalDevice,
    pMemoryProperties: *mut VkPhysicalDeviceMemoryProperties2,
);
pub type PfnVkGetPhysicalDeviceQueueFamilyProperties = unsafe extern "system" fn(
    physicalDevice: VkPhysicalDevice,
    pQueueFamilyPropertyCount: *mut u32,
    pQueueFamilyProperties: *mut VkQueueFamilyProperties,
);
pub type PfnVkGetPhysicalDeviceCooperativeMatrixPropertiesKHR = unsafe extern "system" fn(
    physicalDevice: VkPhysicalDevice,
    pPropertyCount: *mut u32,
    pProperties: *mut VkCooperativeMatrixPropertiesKHR,
) -> VkResult;
pub type PfnVkCreateDevice = unsafe extern "system" fn(
    physicalDevice: VkPhysicalDevice,
    pCreateInfo: *const VkDeviceCreateInfo,
    pAllocator: *const c_void,
    pDevice: *mut VkDevice,
) -> VkResult;
pub type PfnVkDestroyDevice =
    unsafe extern "system" fn(device: VkDevice, pAllocator: *const c_void);
pub type PfnVkGetDeviceQueue = unsafe extern "system" fn(
    device: VkDevice,
    queueFamilyIndex: u32,
    queueIndex: u32,
    pQueue: *mut VkQueue,
);
pub type PfnVkDeviceWaitIdle = unsafe extern "system" fn(device: VkDevice) -> VkResult;
pub type PfnVkQueueSubmit = unsafe extern "system" fn(
    queue: VkQueue,
    submitCount: u32,
    pSubmits: *const VkSubmitInfo,
    fence: VkFence,
) -> VkResult;
pub type PfnVkCreateCommandPool = unsafe extern "system" fn(
    device: VkDevice,
    pCreateInfo: *const VkCommandPoolCreateInfo,
    pAllocator: *const c_void,
    pCommandPool: *mut VkCommandPool,
) -> VkResult;
pub type PfnVkDestroyCommandPool = unsafe extern "system" fn(
    device: VkDevice,
    commandPool: VkCommandPool,
    pAllocator: *const c_void,
);
pub type PfnVkAllocateCommandBuffers = unsafe extern "system" fn(
    device: VkDevice,
    pAllocateInfo: *const VkCommandBufferAllocateInfo,
    pCommandBuffers: *mut VkCommandBuffer,
) -> VkResult;
pub type PfnVkBeginCommandBuffer = unsafe extern "system" fn(
    commandBuffer: VkCommandBuffer,
    pBeginInfo: *const VkCommandBufferBeginInfo,
) -> VkResult;
pub type PfnVkEndCommandBuffer = unsafe extern "system" fn(commandBuffer: VkCommandBuffer) -> VkResult;
pub type PfnVkResetCommandBuffer =
    unsafe extern "system" fn(commandBuffer: VkCommandBuffer, flags: VkFlags) -> VkResult;
pub type PfnVkCreateBuffer = unsafe extern "system" fn(
    device: VkDevice,
    pCreateInfo: *const VkBufferCreateInfo,
    pAllocator: *const c_void,
    pBuffer: *mut VkBuffer,
) -> VkResult;
pub type PfnVkDestroyBuffer = unsafe extern "system" fn(
    device: VkDevice,
    buffer: VkBuffer,
    pAllocator: *const c_void,
);
pub type PfnVkGetBufferMemoryRequirements = unsafe extern "system" fn(
    device: VkDevice,
    buffer: VkBuffer,
    pMemoryRequirements: *mut VkMemoryRequirements,
);
pub type PfnVkAllocateMemory = unsafe extern "system" fn(
    device: VkDevice,
    pAllocateInfo: *const VkMemoryAllocateInfo,
    pAllocator: *const c_void,
    pMemory: *mut VkDeviceMemory,
) -> VkResult;
pub type PfnVkFreeMemory = unsafe extern "system" fn(
    device: VkDevice,
    memory: VkDeviceMemory,
    pAllocator: *const c_void,
);
pub type PfnVkBindBufferMemory = unsafe extern "system" fn(
    device: VkDevice,
    buffer: VkBuffer,
    memory: VkDeviceMemory,
    memoryOffset: VkDeviceSize,
) -> VkResult;
pub type PfnVkMapMemory = unsafe extern "system" fn(
    device: VkDevice,
    memory: VkDeviceMemory,
    offset: VkDeviceSize,
    size: VkDeviceSize,
    flags: VkFlags,
    ppData: *mut *mut c_void,
) -> VkResult;
pub type PfnVkUnmapMemory = unsafe extern "system" fn(device: VkDevice, memory: VkDeviceMemory);
pub type PfnVkGetBufferDeviceAddress = unsafe extern "system" fn(
    device: VkDevice,
    pInfo: *const VkBufferDeviceAddressInfo,
) -> VkDeviceAddress;
pub type PfnVkCreateSemaphore = unsafe extern "system" fn(
    device: VkDevice,
    pCreateInfo: *const VkSemaphoreCreateInfo,
    pAllocator: *const c_void,
    pSemaphore: *mut VkSemaphore,
) -> VkResult;
pub type PfnVkDestroySemaphore = unsafe extern "system" fn(
    device: VkDevice,
    semaphore: VkSemaphore,
    pAllocator: *const c_void,
);
pub type PfnVkWaitSemaphores = unsafe extern "system" fn(
    device: VkDevice,
    pWaitInfo: *const VkSemaphoreWaitInfo,
    timeout: u64,
) -> VkResult;
pub type PfnVkCreateFence = unsafe extern "system" fn(
    device: VkDevice,
    pCreateInfo: *const VkFenceCreateInfo,
    pAllocator: *const c_void,
    pFence: *mut VkFence,
) -> VkResult;
pub type PfnVkDestroyFence =
    unsafe extern "system" fn(device: VkDevice, fence: VkFence, pAllocator: *const c_void);
pub type PfnVkWaitForFences = unsafe extern "system" fn(
    device: VkDevice,
    fenceCount: u32,
    pFences: *const VkFence,
    waitAll: VkBool32,
    timeout: u64,
) -> VkResult;
pub type PfnVkResetFences = unsafe extern "system" fn(
    device: VkDevice,
    fenceCount: u32,
    pFences: *const VkFence,
) -> VkResult;
pub type PfnVkCreateQueryPool = unsafe extern "system" fn(
    device: VkDevice,
    pCreateInfo: *const VkQueryPoolCreateInfo,
    pAllocator: *const c_void,
    pQueryPool: *mut VkQueryPool,
) -> VkResult;
pub type PfnVkDestroyQueryPool = unsafe extern "system" fn(
    device: VkDevice,
    queryPool: VkQueryPool,
    pAllocator: *const c_void,
);
pub type PfnVkGetQueryPoolResults = unsafe extern "system" fn(
    device: VkDevice,
    queryPool: VkQueryPool,
    firstQuery: u32,
    queryCount: u32,
    dataSize: usize,
    pData: *mut c_void,
    stride: VkDeviceSize,
    flags: VkFlags,
) -> VkResult;
pub type PfnVkCreateShaderModule = unsafe extern "system" fn(
    device: VkDevice,
    pCreateInfo: *const VkShaderModuleCreateInfo,
    pAllocator: *const c_void,
    pShaderModule: *mut VkShaderModule,
) -> VkResult;
pub type PfnVkDestroyShaderModule = unsafe extern "system" fn(
    device: VkDevice,
    shaderModule: VkShaderModule,
    pAllocator: *const c_void,
);
pub type PfnVkCreatePipelineLayout = unsafe extern "system" fn(
    device: VkDevice,
    pCreateInfo: *const VkPipelineLayoutCreateInfo,
    pAllocator: *const c_void,
    pPipelineLayout: *mut VkPipelineLayout,
) -> VkResult;
pub type PfnVkDestroyPipelineLayout = unsafe extern "system" fn(
    device: VkDevice,
    pipelineLayout: VkPipelineLayout,
    pAllocator: *const c_void,
);
pub type PfnVkCreatePipelineCache = unsafe extern "system" fn(
    device: VkDevice,
    pCreateInfo: *const VkPipelineCacheCreateInfo,
    pAllocator: *const c_void,
    pPipelineCache: *mut VkPipelineCache,
) -> VkResult;
pub type PfnVkDestroyPipelineCache = unsafe extern "system" fn(
    device: VkDevice,
    pipelineCache: VkPipelineCache,
    pAllocator: *const c_void,
);
pub type PfnVkCreateComputePipelines = unsafe extern "system" fn(
    device: VkDevice,
    pipelineCache: VkPipelineCache,
    createInfoCount: u32,
    pCreateInfos: *const VkComputePipelineCreateInfo,
    pAllocator: *const c_void,
    pPipelines: *mut VkPipeline,
) -> VkResult;
pub type PfnVkDestroyPipeline = unsafe extern "system" fn(
    device: VkDevice,
    pipeline: VkPipeline,
    pAllocator: *const c_void,
);
pub type PfnVkCmdBindPipeline = unsafe extern "system" fn(
    commandBuffer: VkCommandBuffer,
    pipelineBindPoint: u32,
    pipeline: VkPipeline,
);
pub type PfnVkCmdPushConstants = unsafe extern "system" fn(
    commandBuffer: VkCommandBuffer,
    layout: VkPipelineLayout,
    stageFlags: VkFlags,
    offset: u32,
    size: u32,
    pValues: *const c_void,
);
pub type PfnVkCmdDispatch = unsafe extern "system" fn(
    commandBuffer: VkCommandBuffer,
    groupCountX: u32,
    groupCountY: u32,
    groupCountZ: u32,
);
pub type PfnVkCmdCopyBuffer = unsafe extern "system" fn(
    commandBuffer: VkCommandBuffer,
    srcBuffer: VkBuffer,
    dstBuffer: VkBuffer,
    regionCount: u32,
    pRegions: *const VkBufferCopy,
);
pub type PfnVkCmdPipelineBarrier = unsafe extern "system" fn(
    commandBuffer: VkCommandBuffer,
    srcStageMask: VkFlags,
    dstStageMask: VkFlags,
    dependencyFlags: VkFlags,
    memoryBarrierCount: u32,
    pMemoryBarriers: *const VkMemoryBarrier,
    bufferMemoryBarrierCount: u32,
    pBufferMemoryBarriers: *const c_void,
    imageMemoryBarrierCount: u32,
    pImageMemoryBarriers: *const c_void,
);
pub type PfnVkCmdResetQueryPool = unsafe extern "system" fn(
    commandBuffer: VkCommandBuffer,
    queryPool: VkQueryPool,
    firstQuery: u32,
    queryCount: u32,
);
pub type PfnVkCmdWriteTimestamp = unsafe extern "system" fn(
    commandBuffer: VkCommandBuffer,
    pipelineStage: VkFlags,
    queryPool: VkQueryPool,
    query: u32,
);
pub type PfnVkGetPipelineExecutablePropertiesKHR = unsafe extern "system" fn(
    device: VkDevice,
    pPipelineInfo: *const VkPipelineInfoKHR,
    pExecutableCount: *mut u32,
    pProperties: *mut VkPipelineExecutablePropertiesKHR,
) -> VkResult;
pub type PfnVkGetPipelineExecutableStatisticsKHR = unsafe extern "system" fn(
    device: VkDevice,
    pExecutableInfo: *const VkPipelineExecutableInfoKHR,
    pStatisticCount: *mut u32,
    pStatistics: *mut VkPipelineExecutableStatisticKHR,
) -> VkResult;
pub type PfnVkGetPipelineExecutableInternalRepresentationsKHR = unsafe extern "system" fn(
    device: VkDevice,
    pExecutableInfo: *const VkPipelineExecutableInfoKHR,
    pInternalRepresentationCount: *mut u32,
    pInternalRepresentations: *mut VkPipelineExecutableInternalRepresentationKHR,
) -> VkResult;

/// Raw dynamic handle to `vulkan-1.dll` / `libvulkan.so.1`.
pub struct VulkanLib {
    #[cfg(windows)]
    _module: isize,
    #[cfg(unix)]
    _module: *mut c_void,
    get_instance_proc_addr: PfnVkGetInstanceProcAddr,
}

// SAFETY: Vulkan loader function pointers are process-wide thread-safe.
unsafe impl Send for VulkanLib {}
// SAFETY: Vulkan loader function pointers are immutable and thread-safe while `VulkanLib` stays alive.
unsafe impl Sync for VulkanLib {}

impl Drop for VulkanLib {
    fn drop(&mut self) {
        #[cfg(windows)]
        // SAFETY: `_module` was opened via `load_windows_system32_dll` and has not been freed yet.
        unsafe {
            if self._module != 0 {
                use windows_sys::Win32::Foundation::FreeLibrary;
                let _ = FreeLibrary(self._module as _);
                self._module = 0;
            }
        }
        #[cfg(unix)]
        // SAFETY: `_module` is a live `dlopen` handle owned by `self`.
        unsafe {
            if !self._module.is_null() {
                libc::dlclose(self._module);
                self._module = ptr::null_mut();
            }
        }
    }
}

impl VulkanLib {
    pub fn load() -> Result<Self, String> {
        #[cfg(windows)]
        {
            use windows_sys::Win32::Foundation::FreeLibrary;
            use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
            let h = crate::fs_util::load_windows_system32_dll("vulkan-1.dll")
                .ok_or_else(|| "Failed loading vulkan-1.dll from System32".to_string())?;
            // SAFETY: `h` is non-null live HMODULE, ASCII symbol name NUL-terminated.
            let sym = unsafe { GetProcAddress(h, c"vkGetInstanceProcAddr".as_ptr().cast::<u8>()) };
            let Some(f) = sym else {
                // SAFETY: `h` is a valid module handle from `load_windows_system32_dll` being released on error.
                unsafe {
                    let _ = FreeLibrary(h);
                }
                return Err("Missing vkGetInstanceProcAddr in vulkan-1.dll".to_string());
            };
            // SAFETY: `f` is `vkGetInstanceProcAddr`.
            let get_instance_proc_addr: PfnVkGetInstanceProcAddr =
                unsafe { std::mem::transmute(f) };
            Ok(Self {
                _module: h as isize,
                get_instance_proc_addr,
            })
        }
        #[cfg(unix)]
        {
            // SAFETY: NUL-terminated versioned soname C string.
            let module = unsafe {
                libc::dlopen(
                    b"libvulkan.so.1\0".as_ptr() as *const c_char,
                    libc::RTLD_NOW | libc::RTLD_LOCAL,
                )
            };
            if module.is_null() {
                return Err("Failed loading libvulkan.so.1".to_string());
            }
            // SAFETY: `module` is valid dlopen handle.
            let sym = unsafe { libc::dlsym(module, b"vkGetInstanceProcAddr\0".as_ptr() as *const c_char) };
            if sym.is_null() {
                // SAFETY: `module` is a valid non-null `dlopen` handle being closed on lookup failure.
                unsafe {
                    libc::dlclose(module);
                }
                return Err("Missing vkGetInstanceProcAddr in libvulkan.so.1".to_string());
            }
            // SAFETY: `sym` is `vkGetInstanceProcAddr`.
            let get_instance_proc_addr: PfnVkGetInstanceProcAddr =
                unsafe { std::mem::transmute(sym) };
            Ok(Self {
                _module: module,
                get_instance_proc_addr,
            })
        }
    }

    /// Loads an instance-level (or global when `instance == null`) Vulkan procedure.
    ///
    /// # Safety
    ///
    /// `instance` must be valid (or null for global commands), `name` must be NUL-terminated, and `T` must have the exact ABI/signature of that Vulkan command.
    pub unsafe fn load_inst_fn<T>(&self, instance: VkInstance, name: &[u8]) -> Result<T, String> {
        debug_assert!(name.ends_with(b"\0"));
        // SAFETY: `name` is NUL-terminated and `T` is the caller-verified function-pointer type matching `vkGetInstanceProcAddr`.
        unsafe {
            let raw = (self.get_instance_proc_addr)(instance, name.as_ptr() as *const c_char);
            if raw.is_null() {
                let s = CStr::from_bytes_with_nul(name)
                    .map(|c| c.to_string_lossy().into_owned())
                    .unwrap_or_else(|_| "unknown".into());
                return Err(format!("Vulkan symbol '{}' unavailable", s));
            }
            Ok(std::mem::transmute_copy(&raw))
        }
    }

    /// Optionally loads an extension instance-level Vulkan procedure (`None` if absent).
    ///
    /// # Safety
    ///
    /// `instance` must be valid, `name` must be NUL-terminated, and `T` must match the target Vulkan function pointer type.
    pub unsafe fn load_inst_fn_opt<T>(&self, instance: VkInstance, name: &[u8]) -> Option<T> {
        debug_assert!(name.ends_with(b"\0"));
        // SAFETY: `name` is NUL-terminated and `T` matches the returned Vulkan command signature.
        unsafe {
            let raw = (self.get_instance_proc_addr)(instance, name.as_ptr() as *const c_char);
            if raw.is_null() {
                None
            } else {
                Some(std::mem::transmute_copy(&raw))
            }
        }
    }
}

pub struct InstanceFns {
    pub destroy_instance: PfnVkDestroyInstance,
    pub enumerate_physical_devices: PfnVkEnumeratePhysicalDevices,
    pub enumerate_device_extension_properties: PfnVkEnumerateDeviceExtensionProperties,
    pub get_physical_device_properties2: PfnVkGetPhysicalDeviceProperties2,
    pub get_physical_device_features2: PfnVkGetPhysicalDeviceFeatures2,
    pub get_physical_device_memory_properties2: PfnVkGetPhysicalDeviceMemoryProperties2,
    pub get_physical_device_queue_family_properties: PfnVkGetPhysicalDeviceQueueFamilyProperties,
    pub get_physical_device_cooperative_matrix_properties_khr:
        Option<PfnVkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>,
    pub create_device: PfnVkCreateDevice,
    pub get_device_proc_addr: PfnVkGetDeviceProcAddr,
}

impl InstanceFns {
    /// Resolves all required and optional instance-level Vulkan function pointers for `instance`.
    ///
    /// # Safety
    ///
    /// `instance` must be a valid `VkInstance` created while `lib` remains loaded.
    pub unsafe fn load(lib: &VulkanLib, instance: VkInstance) -> Result<Self, String> {
        // SAFETY: `instance` is valid and each field's `PfnVk*` type matches the literal Vulkan command name passed to `load_inst_fn`.
        unsafe {
            Ok(Self {
                destroy_instance: lib.load_inst_fn(instance, b"vkDestroyInstance\0")?,
                enumerate_physical_devices: lib.load_inst_fn(instance, b"vkEnumeratePhysicalDevices\0")?,
                enumerate_device_extension_properties: lib
                    .load_inst_fn(instance, b"vkEnumerateDeviceExtensionProperties\0")?,
                get_physical_device_properties2: lib
                    .load_inst_fn(instance, b"vkGetPhysicalDeviceProperties2\0")?,
                get_physical_device_features2: lib
                    .load_inst_fn(instance, b"vkGetPhysicalDeviceFeatures2\0")?,
                get_physical_device_memory_properties2: lib
                    .load_inst_fn(instance, b"vkGetPhysicalDeviceMemoryProperties2\0")?,
                get_physical_device_queue_family_properties: lib
                    .load_inst_fn(instance, b"vkGetPhysicalDeviceQueueFamilyProperties\0")?,
                get_physical_device_cooperative_matrix_properties_khr: lib
                    .load_inst_fn_opt(instance, b"vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR\0"),
                create_device: lib.load_inst_fn(instance, b"vkCreateDevice\0")?,
                get_device_proc_addr: lib.load_inst_fn(instance, b"vkGetDeviceProcAddr\0")?,
            })
        }
    }
}

pub struct DeviceFns {
    pub destroy_device: PfnVkDestroyDevice,
    pub get_device_queue: PfnVkGetDeviceQueue,
    pub device_wait_idle: PfnVkDeviceWaitIdle,
    pub queue_submit: PfnVkQueueSubmit,
    pub create_command_pool: PfnVkCreateCommandPool,
    pub destroy_command_pool: PfnVkDestroyCommandPool,
    pub allocate_command_buffers: PfnVkAllocateCommandBuffers,
    pub begin_command_buffer: PfnVkBeginCommandBuffer,
    pub end_command_buffer: PfnVkEndCommandBuffer,
    pub reset_command_buffer: PfnVkResetCommandBuffer,
    pub create_buffer: PfnVkCreateBuffer,
    pub destroy_buffer: PfnVkDestroyBuffer,
    pub get_buffer_memory_requirements: PfnVkGetBufferMemoryRequirements,
    pub allocate_memory: PfnVkAllocateMemory,
    pub free_memory: PfnVkFreeMemory,
    pub bind_buffer_memory: PfnVkBindBufferMemory,
    pub map_memory: PfnVkMapMemory,
    pub unmap_memory: PfnVkUnmapMemory,
    pub get_buffer_device_address: PfnVkGetBufferDeviceAddress,
    pub create_semaphore: PfnVkCreateSemaphore,
    pub destroy_semaphore: PfnVkDestroySemaphore,
    pub wait_semaphores: PfnVkWaitSemaphores,
    pub create_fence: PfnVkCreateFence,
    pub destroy_fence: PfnVkDestroyFence,
    pub wait_for_fences: PfnVkWaitForFences,
    pub reset_fences: PfnVkResetFences,
    pub create_query_pool: PfnVkCreateQueryPool,
    pub destroy_query_pool: PfnVkDestroyQueryPool,
    pub get_query_pool_results: PfnVkGetQueryPoolResults,
    pub create_shader_module: PfnVkCreateShaderModule,
    pub destroy_shader_module: PfnVkDestroyShaderModule,
    pub create_pipeline_layout: PfnVkCreatePipelineLayout,
    pub destroy_pipeline_layout: PfnVkDestroyPipelineLayout,
    pub create_pipeline_cache: PfnVkCreatePipelineCache,
    pub destroy_pipeline_cache: PfnVkDestroyPipelineCache,
    pub create_compute_pipelines: PfnVkCreateComputePipelines,
    pub destroy_pipeline: PfnVkDestroyPipeline,
    pub cmd_bind_pipeline: PfnVkCmdBindPipeline,
    pub cmd_push_constants: PfnVkCmdPushConstants,
    pub cmd_dispatch: PfnVkCmdDispatch,
    pub cmd_copy_buffer: PfnVkCmdCopyBuffer,
    pub cmd_pipeline_barrier: PfnVkCmdPipelineBarrier,
    pub cmd_reset_query_pool: PfnVkCmdResetQueryPool,
    pub cmd_write_timestamp: PfnVkCmdWriteTimestamp,
    pub get_pipeline_executable_properties_khr: Option<PfnVkGetPipelineExecutablePropertiesKHR>,
    pub get_pipeline_executable_statistics_khr: Option<PfnVkGetPipelineExecutableStatisticsKHR>,
    pub get_pipeline_executable_internal_representations_khr:
        Option<PfnVkGetPipelineExecutableInternalRepresentationsKHR>,
}

impl DeviceFns {
    /// Resolves all required and optional device-level Vulkan function pointers for `device`.
    ///
    /// # Safety
    ///
    /// `device` must be a valid `VkDevice` compatible with `get_device_proc_addr`.
    pub unsafe fn load(get_device_proc_addr: PfnVkGetDeviceProcAddr, device: VkDevice) -> Result<Self, String> {
        /// # Safety
        /// `device` must be valid, `name` must be NUL-terminated, and `T` must match the target Vulkan device command ABI.
        unsafe fn load_fn<T>(
            gdpa: PfnVkGetDeviceProcAddr,
            device: VkDevice,
            name: &[u8],
        ) -> Result<T, String> {
            // SAFETY: `name` is NUL-terminated and `T` matches the Vulkan command signature per caller contract.
            unsafe {
                let raw = gdpa(device, name.as_ptr() as *const c_char);
                if raw.is_null() {
                    let s = CStr::from_bytes_with_nul(name)
                        .map(|c| c.to_string_lossy().into_owned())
                        .unwrap_or_else(|_| "unknown".into());
                    return Err(format!("Vulkan device symbol '{}' unavailable", s));
                }
                Ok(std::mem::transmute_copy(&raw))
            }
        }

        /// # Safety
        /// `device` must be valid, `name` must be NUL-terminated, and `T` must match the target Vulkan device command ABI.
        unsafe fn load_fn_opt<T>(
            gdpa: PfnVkGetDeviceProcAddr,
            device: VkDevice,
            name: &[u8],
        ) -> Option<T> {
            // SAFETY: `name` is NUL-terminated and `T` matches the Vulkan command signature per caller contract.
            unsafe {
                let raw = gdpa(device, name.as_ptr() as *const c_char);
                if raw.is_null() {
                    None
                } else {
                    Some(std::mem::transmute_copy(&raw))
                }
            }
        }

        // SAFETY: `device` is valid and each field's `PfnVk*` type matches its literal Vulkan command name.
        unsafe {
            Ok(Self {
            destroy_device: load_fn(get_device_proc_addr, device, b"vkDestroyDevice\0")?,
            get_device_queue: load_fn(get_device_proc_addr, device, b"vkGetDeviceQueue\0")?,
            device_wait_idle: load_fn(get_device_proc_addr, device, b"vkDeviceWaitIdle\0")?,
            queue_submit: load_fn(get_device_proc_addr, device, b"vkQueueSubmit\0")?,
            create_command_pool: load_fn(get_device_proc_addr, device, b"vkCreateCommandPool\0")?,
            destroy_command_pool: load_fn(get_device_proc_addr, device, b"vkDestroyCommandPool\0")?,
            allocate_command_buffers: load_fn(
                get_device_proc_addr,
                device,
                b"vkAllocateCommandBuffers\0",
            )?,
            begin_command_buffer: load_fn(get_device_proc_addr, device, b"vkBeginCommandBuffer\0")?,
            end_command_buffer: load_fn(get_device_proc_addr, device, b"vkEndCommandBuffer\0")?,
            reset_command_buffer: load_fn(get_device_proc_addr, device, b"vkResetCommandBuffer\0")?,
            create_buffer: load_fn(get_device_proc_addr, device, b"vkCreateBuffer\0")?,
            destroy_buffer: load_fn(get_device_proc_addr, device, b"vkDestroyBuffer\0")?,
            get_buffer_memory_requirements: load_fn(
                get_device_proc_addr,
                device,
                b"vkGetBufferMemoryRequirements\0",
            )?,
            allocate_memory: load_fn(get_device_proc_addr, device, b"vkAllocateMemory\0")?,
            free_memory: load_fn(get_device_proc_addr, device, b"vkFreeMemory\0")?,
            bind_buffer_memory: load_fn(get_device_proc_addr, device, b"vkBindBufferMemory\0")?,
            map_memory: load_fn(get_device_proc_addr, device, b"vkMapMemory\0")?,
            unmap_memory: load_fn(get_device_proc_addr, device, b"vkUnmapMemory\0")?,
            get_buffer_device_address: load_fn(
                get_device_proc_addr,
                device,
                b"vkGetBufferDeviceAddress\0",
            )?,
            create_semaphore: load_fn(get_device_proc_addr, device, b"vkCreateSemaphore\0")?,
            destroy_semaphore: load_fn(get_device_proc_addr, device, b"vkDestroySemaphore\0")?,
            wait_semaphores: load_fn(get_device_proc_addr, device, b"vkWaitSemaphores\0")?,
            create_fence: load_fn(get_device_proc_addr, device, b"vkCreateFence\0")?,
            destroy_fence: load_fn(get_device_proc_addr, device, b"vkDestroyFence\0")?,
            wait_for_fences: load_fn(get_device_proc_addr, device, b"vkWaitForFences\0")?,
            reset_fences: load_fn(get_device_proc_addr, device, b"vkResetFences\0")?,
            create_query_pool: load_fn(get_device_proc_addr, device, b"vkCreateQueryPool\0")?,
            destroy_query_pool: load_fn(get_device_proc_addr, device, b"vkDestroyQueryPool\0")?,
            get_query_pool_results: load_fn(
                get_device_proc_addr,
                device,
                b"vkGetQueryPoolResults\0",
            )?,
            create_shader_module: load_fn(get_device_proc_addr, device, b"vkCreateShaderModule\0")?,
            destroy_shader_module: load_fn(
                get_device_proc_addr,
                device,
                b"vkDestroyShaderModule\0",
            )?,
            create_pipeline_layout: load_fn(
                get_device_proc_addr,
                device,
                b"vkCreatePipelineLayout\0",
            )?,
            destroy_pipeline_layout: load_fn(
                get_device_proc_addr,
                device,
                b"vkDestroyPipelineLayout\0",
            )?,
            create_pipeline_cache: load_fn(
                get_device_proc_addr,
                device,
                b"vkCreatePipelineCache\0",
            )?,
            destroy_pipeline_cache: load_fn(
                get_device_proc_addr,
                device,
                b"vkDestroyPipelineCache\0",
            )?,
            create_compute_pipelines: load_fn(
                get_device_proc_addr,
                device,
                b"vkCreateComputePipelines\0",
            )?,
            destroy_pipeline: load_fn(get_device_proc_addr, device, b"vkDestroyPipeline\0")?,
            cmd_bind_pipeline: load_fn(get_device_proc_addr, device, b"vkCmdBindPipeline\0")?,
            cmd_push_constants: load_fn(get_device_proc_addr, device, b"vkCmdPushConstants\0")?,
            cmd_dispatch: load_fn(get_device_proc_addr, device, b"vkCmdDispatch\0")?,
            cmd_copy_buffer: load_fn(get_device_proc_addr, device, b"vkCmdCopyBuffer\0")?,
            cmd_pipeline_barrier: load_fn(
                get_device_proc_addr,
                device,
                b"vkCmdPipelineBarrier\0",
            )?,
            cmd_reset_query_pool: load_fn(get_device_proc_addr, device, b"vkCmdResetQueryPool\0")?,
            cmd_write_timestamp: load_fn(get_device_proc_addr, device, b"vkCmdWriteTimestamp\0")?,
            get_pipeline_executable_properties_khr: load_fn_opt(
                get_device_proc_addr,
                device,
                b"vkGetPipelineExecutablePropertiesKHR\0",
            ),
            get_pipeline_executable_statistics_khr: load_fn_opt(
                get_device_proc_addr,
                device,
                b"vkGetPipelineExecutableStatisticsKHR\0",
            ),
            get_pipeline_executable_internal_representations_khr: load_fn_opt(
                get_device_proc_addr,
                device,
                b"vkGetPipelineExecutableInternalRepresentationsKHR\0",
            ),
        })
        }
    }
}

#[repr(C)]
#[derive(Default)]
pub struct NvmlMemory {
    pub total: u64,
    pub free: u64,
    pub used: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
#[allow(dead_code)]
struct NvmlProcessInfoV1 {
    pid: u32,
    used_gpu_memory: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
#[allow(dead_code)]
struct NvmlProcessInfoV2 {
    pid: u32,
    used_gpu_memory: u64,
    gpu_instance_id: u32,
    compute_instance_id: u32,
}

const NVML_CLOCK_GRAPHICS: u32 = 0;
const NVML_CLOCK_SM: u32 = 1;
const NVML_CLOCK_MEM: u32 = 2;

type PfnNvmlInitV2 = unsafe extern "C" fn() -> i32;
type PfnNvmlDeviceGetCountV2 = unsafe extern "C" fn(*mut u32) -> i32;
type PfnNvmlDeviceGetHandleByIndexV2 = unsafe extern "C" fn(u32, *mut *mut c_void) -> i32;
type PfnNvmlDeviceGetHandleByUUID = unsafe extern "C" fn(*const c_char, *mut *mut c_void) -> i32;
type PfnNvmlDeviceGetUUID = unsafe extern "C" fn(*mut c_void, *mut c_char, u32) -> i32;
type PfnNvmlDeviceGetMemoryInfo = unsafe extern "C" fn(*mut c_void, *mut NvmlMemory) -> i32;
type PfnNvmlDeviceGetClockInfo = unsafe extern "C" fn(*mut c_void, u32, *mut u32) -> i32;
type PfnNvmlDeviceGetPowerUsage = unsafe extern "C" fn(*mut c_void, *mut u32) -> i32;
type PfnNvmlDeviceGetThrottleReasons = unsafe extern "C" fn(*mut c_void, *mut u64) -> i32;
type PfnNvmlDeviceGetRunningProcessesV1 =
    unsafe extern "C" fn(*mut c_void, *mut u32, *mut NvmlProcessInfoV1) -> i32;
type PfnNvmlDeviceGetRunningProcessesV2 =
    unsafe extern "C" fn(*mut c_void, *mut u32, *mut NvmlProcessInfoV2) -> i32;

#[derive(Clone, Copy)]
#[allow(dead_code)]
enum NvmlRunningProcsFn {
    V2Legacy(PfnNvmlDeviceGetRunningProcessesV1),
    V3(PfnNvmlDeviceGetRunningProcessesV2),
}

/// Snapshot of live NVML hardware telemetry (clocks, board power, throttle state).
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct NvmlTelemetrySnapshot {
    pub sm_clock_mhz: Option<u32>,
    pub mem_clock_mhz: Option<u32>,
    pub power_mw: Option<u32>,
    pub throttle_reasons: Option<u64>,
    #[serde(default)]
    pub throttle_labels: Vec<String>,
}

/// Decodes NVML `nvmlClocksThrottleReasons*` bitmask into human-readable labels.
pub fn decode_nvml_throttle_reasons(mask: u64) -> Vec<String> {
    if mask == 0 {
        return vec!["None".to_string()];
    }
    const BITS: &[(u64, &str)] = &[
        (0x0000_0000_0000_0001, "GpuIdle"),
        (0x0000_0000_0000_0002, "ApplicationsClocksSetting"),
        (0x0000_0000_0000_0004, "SwPowerCap"),
        (0x0000_0000_0000_0008, "HwSlowdown"),
        (0x0000_0000_0000_0010, "SyncBoost"),
        (0x0000_0000_0000_0020, "SwThermalSlowdown"),
        (0x0000_0000_0000_0040, "HwThermalSlowdown"),
        (0x0000_0000_0000_0080, "HwPowerBrakeSlowdown"),
        (0x0000_0000_0000_0100, "DisplayClockSetting"),
    ];
    let mut out = Vec::new();
    let mut rem = mask;
    for &(bit, label) in BITS {
        if (mask & bit) != 0 {
            out.push(label.to_string());
            rem &= !bit;
        }
    }
    if rem != 0 {
        out.push(format!("0x{rem:x}"));
    }
    out
}

/// Optional dynamic NVML handle (`nvml.dll` / `libnvidia-ml.so.1`) for hardware VRAM & clock monitoring.
pub struct NvmlMonitor {
    device_handle: *mut c_void,
    get_memory_info: PfnNvmlDeviceGetMemoryInfo,
    get_clock_info: Option<PfnNvmlDeviceGetClockInfo>,
    get_power_usage: Option<PfnNvmlDeviceGetPowerUsage>,
    get_throttle_reasons: Option<PfnNvmlDeviceGetThrottleReasons>,
    get_device_uuid: Option<PfnNvmlDeviceGetUUID>,
    #[allow(dead_code)]
    get_compute_processes: Option<NvmlRunningProcsFn>,
    #[allow(dead_code)]
    get_graphics_processes: Option<NvmlRunningProcsFn>,
}

// SAFETY: NVML device handle query is thread-safe after `nvmlInit_v2`.
unsafe impl Send for NvmlMonitor {}
// SAFETY: NVML queries are thread-safe after `nvmlInit_v2`.
unsafe impl Sync for NvmlMonitor {}

#[derive(Clone, Copy)]
struct NvmlSymbols {
    get_count: Option<PfnNvmlDeviceGetCountV2>,
    get_handle_by_index: PfnNvmlDeviceGetHandleByIndexV2,
    get_handle_by_uuid: Option<PfnNvmlDeviceGetHandleByUUID>,
    get_uuid: Option<PfnNvmlDeviceGetUUID>,
    get_mem: PfnNvmlDeviceGetMemoryInfo,
    get_clk: Option<PfnNvmlDeviceGetClockInfo>,
    get_pwr: Option<PfnNvmlDeviceGetPowerUsage>,
    get_thr: Option<PfnNvmlDeviceGetThrottleReasons>,
    get_compute_procs: Option<NvmlRunningProcsFn>,
    get_graphics_procs: Option<NvmlRunningProcsFn>,
}

fn load_nvml_symbols() -> Option<&'static NvmlSymbols> {
    static NVML_SYMS: std::sync::OnceLock<Option<NvmlSymbols>> = std::sync::OnceLock::new();
    NVML_SYMS
        .get_or_init(|| {
            #[cfg(windows)]
            // SAFETY: `nvml.dll` is loaded from System32 once and kept loaded on success; resolved NVML symbols match their C ABI typedefs.
            unsafe {
                use windows_sys::Win32::Foundation::FreeLibrary;
                use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
                let h = crate::fs_util::load_windows_system32_dll("nvml.dll")?;
                let res = (|| {
                    let p_init = GetProcAddress(h, c"nvmlInit_v2".as_ptr().cast::<u8>())?;
                    let p_cnt = GetProcAddress(h, c"nvmlDeviceGetCount_v2".as_ptr().cast::<u8>());
                    let p_handle = GetProcAddress(h, c"nvmlDeviceGetHandleByIndex_v2".as_ptr().cast::<u8>())?;
                    let p_huuid = GetProcAddress(h, c"nvmlDeviceGetHandleByUUID".as_ptr().cast::<u8>());
                    let p_uuid = GetProcAddress(h, c"nvmlDeviceGetUUID".as_ptr().cast::<u8>());
                    let p_mem = GetProcAddress(h, c"nvmlDeviceGetMemoryInfo".as_ptr().cast::<u8>())?;
                    let p_clk = GetProcAddress(h, c"nvmlDeviceGetClockInfo".as_ptr().cast::<u8>());
                    let p_pwr = GetProcAddress(h, c"nvmlDeviceGetPowerUsage".as_ptr().cast::<u8>());
                    let p_thr = GetProcAddress(
                        h,
                        c"nvmlDeviceGetCurrentClocksThrottleReasons".as_ptr().cast::<u8>(),
                    );
                    let get_compute_procs = if let Some(f) = GetProcAddress(
                        h,
                        c"nvmlDeviceGetComputeRunningProcesses_v3".as_ptr().cast::<u8>(),
                    ) {
                        Some(NvmlRunningProcsFn::V3(
                            std::mem::transmute::<unsafe extern "system" fn() -> isize, PfnNvmlDeviceGetRunningProcessesV2>(f),
                        ))
                    } else {
                        GetProcAddress(h, c"nvmlDeviceGetComputeRunningProcesses_v2".as_ptr().cast::<u8>())
                            .map(|f| {
                                NvmlRunningProcsFn::V2Legacy(
                                    std::mem::transmute::<unsafe extern "system" fn() -> isize, PfnNvmlDeviceGetRunningProcessesV1>(f),
                                )
                            })
                    };
                    let get_graphics_procs = if let Some(f) = GetProcAddress(
                        h,
                        c"nvmlDeviceGetGraphicsRunningProcesses_v3".as_ptr().cast::<u8>(),
                    ) {
                        Some(NvmlRunningProcsFn::V3(
                            std::mem::transmute::<unsafe extern "system" fn() -> isize, PfnNvmlDeviceGetRunningProcessesV2>(f),
                        ))
                    } else {
                        GetProcAddress(h, c"nvmlDeviceGetGraphicsRunningProcesses_v2".as_ptr().cast::<u8>())
                            .map(|f| {
                                NvmlRunningProcsFn::V2Legacy(
                                    std::mem::transmute::<unsafe extern "system" fn() -> isize, PfnNvmlDeviceGetRunningProcessesV1>(f),
                                )
                            })
                    };
                    let init: PfnNvmlInitV2 = std::mem::transmute(p_init);
                    if (init)() != 0 {
                        return None;
                    }
                    Some(NvmlSymbols {
                        get_count: p_cnt.map(|f| std::mem::transmute(f)),
                        get_handle_by_index: std::mem::transmute::<unsafe extern "system" fn() -> isize, PfnNvmlDeviceGetHandleByIndexV2>(p_handle),
                        get_handle_by_uuid: p_huuid.map(|f| std::mem::transmute(f)),
                        get_uuid: p_uuid.map(|f| std::mem::transmute(f)),
                        get_mem: std::mem::transmute::<unsafe extern "system" fn() -> isize, PfnNvmlDeviceGetMemoryInfo>(p_mem),
                        get_clk: p_clk.map(|f| std::mem::transmute(f)),
                        get_pwr: p_pwr.map(|f| std::mem::transmute(f)),
                        get_thr: p_thr.map(|f| std::mem::transmute(f)),
                        get_compute_procs,
                        get_graphics_procs,
                    })
                })();
                if res.is_none() {
                    let _ = FreeLibrary(h);
                }
                res
            }
            #[cfg(unix)]
            // SAFETY: `libnvidia-ml.so.1` is loaded once with `RTLD_LOCAL` and NUL-terminated symbol names matching NVML C ABI typedefs.
            unsafe {
                let h = libc::dlopen(
                    b"libnvidia-ml.so.1\0".as_ptr() as *const c_char,
                    libc::RTLD_NOW | libc::RTLD_LOCAL,
                );
                if h.is_null() {
                    return None;
                }
                let p_init = libc::dlsym(h, b"nvmlInit_v2\0".as_ptr() as *const c_char);
                let p_cnt = libc::dlsym(h, b"nvmlDeviceGetCount_v2\0".as_ptr() as *const c_char);
                let p_handle =
                    libc::dlsym(h, b"nvmlDeviceGetHandleByIndex_v2\0".as_ptr() as *const c_char);
                let p_huuid = libc::dlsym(h, b"nvmlDeviceGetHandleByUUID\0".as_ptr() as *const c_char);
                let p_uuid = libc::dlsym(h, b"nvmlDeviceGetUUID\0".as_ptr() as *const c_char);
                let p_mem = libc::dlsym(h, b"nvmlDeviceGetMemoryInfo\0".as_ptr() as *const c_char);
                let p_clk = libc::dlsym(h, b"nvmlDeviceGetClockInfo\0".as_ptr() as *const c_char);
                let p_pwr = libc::dlsym(h, b"nvmlDeviceGetPowerUsage\0".as_ptr() as *const c_char);
                let p_thr = libc::dlsym(
                    h,
                    b"nvmlDeviceGetCurrentClocksThrottleReasons\0".as_ptr() as *const c_char,
                );
                let p_cprocs_v3 = libc::dlsym(
                    h,
                    b"nvmlDeviceGetComputeRunningProcesses_v3\0".as_ptr() as *const c_char,
                );
                let get_compute_procs = if !p_cprocs_v3.is_null() {
                    Some(NvmlRunningProcsFn::V3(
                        std::mem::transmute::<*mut c_void, PfnNvmlDeviceGetRunningProcessesV2>(
                            p_cprocs_v3,
                        ),
                    ))
                } else {
                    let p_cprocs_v2 = libc::dlsym(
                        h,
                        b"nvmlDeviceGetComputeRunningProcesses_v2\0".as_ptr() as *const c_char,
                    );
                    (!p_cprocs_v2.is_null()).then(|| {
                        NvmlRunningProcsFn::V2Legacy(std::mem::transmute::<
                            *mut c_void,
                            PfnNvmlDeviceGetRunningProcessesV1,
                        >(p_cprocs_v2))
                    })
                };
                let p_gprocs_v3 = libc::dlsym(
                    h,
                    b"nvmlDeviceGetGraphicsRunningProcesses_v3\0".as_ptr() as *const c_char,
                );
                let get_graphics_procs = if !p_gprocs_v3.is_null() {
                    Some(NvmlRunningProcsFn::V3(
                        std::mem::transmute::<*mut c_void, PfnNvmlDeviceGetRunningProcessesV2>(
                            p_gprocs_v3,
                        ),
                    ))
                } else {
                    let p_gprocs_v2 = libc::dlsym(
                        h,
                        b"nvmlDeviceGetGraphicsRunningProcesses_v2\0".as_ptr() as *const c_char,
                    );
                    (!p_gprocs_v2.is_null()).then(|| {
                        NvmlRunningProcsFn::V2Legacy(std::mem::transmute::<
                            *mut c_void,
                            PfnNvmlDeviceGetRunningProcessesV1,
                        >(p_gprocs_v2))
                    })
                };
                if p_init.is_null() || p_handle.is_null() || p_mem.is_null() {
                    libc::dlclose(h);
                    return None;
                }
                let init: PfnNvmlInitV2 = std::mem::transmute::<*mut c_void, PfnNvmlInitV2>(p_init);
                if (init)() != 0 {
                    libc::dlclose(h);
                    return None;
                }
                Some(NvmlSymbols {
                    get_count: (!p_cnt.is_null()).then(|| {
                        std::mem::transmute::<*mut c_void, PfnNvmlDeviceGetCountV2>(p_cnt)
                    }),
                    get_handle_by_index: std::mem::transmute::<
                        *mut c_void,
                        PfnNvmlDeviceGetHandleByIndexV2,
                    >(p_handle),
                    get_handle_by_uuid: (!p_huuid.is_null()).then(|| {
                        std::mem::transmute::<*mut c_void, PfnNvmlDeviceGetHandleByUUID>(p_huuid)
                    }),
                    get_uuid: (!p_uuid.is_null())
                        .then(|| std::mem::transmute::<*mut c_void, PfnNvmlDeviceGetUUID>(p_uuid)),
                    get_mem: std::mem::transmute::<*mut c_void, PfnNvmlDeviceGetMemoryInfo>(p_mem),
                    get_clk: (!p_clk.is_null()).then(|| {
                        std::mem::transmute::<*mut c_void, PfnNvmlDeviceGetClockInfo>(p_clk)
                    }),
                    get_pwr: (!p_pwr.is_null()).then(|| {
                        std::mem::transmute::<*mut c_void, PfnNvmlDeviceGetPowerUsage>(p_pwr)
                    }),
                    get_thr: (!p_thr.is_null()).then(|| {
                        std::mem::transmute::<*mut c_void, PfnNvmlDeviceGetThrottleReasons>(p_thr)
                    }),
                    get_compute_procs,
                    get_graphics_procs,
                })
            }
        })
        .as_ref()
}

impl NvmlMonitor {
    /// Loads NVML bound to GPU index `0`.
    pub fn try_load() -> Option<Self> {
        Self::try_load_for_uuid(None)
    }

    /// Loads NVML bound to the exact hardware adapter matching `target_uuid`, or index `0` when `None`.
    /// When `target_uuid` is provided and NVML cannot find that adapter, returns `None` rather than
    /// binding to a mismatched GPU.
    pub fn try_load_for_uuid(target_uuid: Option<&[u8; 16]>) -> Option<Self> {
        let syms = load_nvml_symbols()?;
        // SAFETY: loaded and initialized NVML symbols inside OnceLock.
        unsafe {
            let mut dev: *mut c_void = ptr::null_mut();
            if let Some(target) = target_uuid.filter(|u| u.iter().any(|&b| b != 0)) {
                let mut matched = false;
                if let Some(by_uuid) = syms.get_handle_by_uuid {
                    let s = crate::types::format_gpu_uuid(target);
                    if let Ok(cs) = std::ffi::CString::new(s) {
                        if by_uuid(cs.as_ptr(), &mut dev) == 0 && !dev.is_null() {
                            matched = true;
                        }
                    }
                }
                if !matched {
                    if let (Some(get_cnt), Some(get_uuid)) = (syms.get_count, syms.get_uuid) {
                        let mut count = 0u32;
                        if get_cnt(&mut count) == 0 {
                            for idx in 0..count {
                                let mut cand: *mut c_void = ptr::null_mut();
                                if (syms.get_handle_by_index)(idx, &mut cand) != 0 || cand.is_null()
                                {
                                    continue;
                                }
                                let mut buf = [0 as c_char; 96];
                                if get_uuid(cand, buf.as_mut_ptr(), buf.len() as u32) == 0 {
                                    buf[buf.len() - 1] = 0;
                                    if let Ok(s) = CStr::from_ptr(buf.as_ptr()).to_str() {
                                        if crate::types::parse_gpu_uuid_bytes(s)
                                            .is_some_and(|u| &u == target)
                                        {
                                            dev = cand;
                                            matched = true;
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if !matched || dev.is_null() {
                    return None;
                }
            } else if (syms.get_handle_by_index)(0, &mut dev) != 0 || dev.is_null() {
                return None;
            }
            Some(Self {
                device_handle: dev,
                get_memory_info: syms.get_mem,
                get_clock_info: syms.get_clk,
                get_power_usage: syms.get_pwr,
                get_throttle_reasons: syms.get_thr,
                get_device_uuid: syms.get_uuid,
                get_compute_processes: syms.get_compute_procs,
                get_graphics_processes: syms.get_graphics_procs,
            })
        }
    }

    /// Queries the 16-byte hardware UUID reported by NVML for this device handle.
    pub fn query_device_uuid(&self) -> Option<[u8; 16]> {
        let f = self.get_device_uuid?;
        let mut buf = [0 as c_char; 96];
        // SAFETY: valid device_handle + writable stack buffer.
        let rc = unsafe { f(self.device_handle, buf.as_mut_ptr(), buf.len() as u32) };
        if rc != 0 {
            return None;
        }
        buf[buf.len() - 1] = 0;
        // SAFETY: Trailing byte is forced to NUL above, guaranteeing a valid C string inside `buf`.
        let s = unsafe { CStr::from_ptr(buf.as_ptr()) }.to_str().ok()?;
        crate::types::parse_gpu_uuid_bytes(s)
    }

    pub fn query_vram_bytes(&self) -> Option<(u64, u64, u64)> {
        let mut mem = NvmlMemory::default();
        // SAFETY: valid device_handle + NvmlMemory out pointer.
        let rc = unsafe { (self.get_memory_info)(self.device_handle, &mut mem) };
        if rc == 0 {
            Some((mem.total, mem.used, mem.free))
        } else {
            None
        }
    }

    /// Queries dedicated VRAM used by `target_pid` via NVML running process lists (non-Windows).
    /// Returns `None` on Windows WDDM (where NVML reports `NVML_VALUE_NOT_AVAILABLE`).
    pub fn query_pid_vram_bytes(&self, _target_pid: u32) -> Option<u64> {
        #[cfg(windows)]
        {
            None
        }
        #[cfg(not(windows))]
        {
            const NVML_ERROR_INSUFFICIENT_SIZE: i32 = 7;
            let query_list = |f: Option<NvmlRunningProcsFn>| -> (bool, Option<u64>) {
                let Some(func) = f else {
                    return (false, None);
                };
                let mut cap = 64usize;
                loop {
                    let mut count = cap as u32;
                    match func {
                        NvmlRunningProcsFn::V3(f3) => {
                            let mut infos = vec![NvmlProcessInfoV2::default(); cap];
                            // SAFETY: valid device_handle + writable vec of `count` V2 (24B) elements matching `_v3`.
                            let rc =
                                unsafe { f3(self.device_handle, &mut count, infos.as_mut_ptr()) };
                            if rc == NVML_ERROR_INSUFFICIENT_SIZE && cap < 4096 {
                                cap = (count as usize).max(cap * 2).min(4096);
                                continue;
                            }
                            if rc != 0 {
                                return (false, None);
                            }
                            let n = (count as usize).min(infos.len());
                            let mut sum = 0u64;
                            let mut found = false;
                            for info in &infos[..n] {
                                if info.pid == _target_pid && info.used_gpu_memory != u64::MAX {
                                    sum = sum.saturating_add(info.used_gpu_memory);
                                    found = true;
                                }
                            }
                            return (true, found.then_some(sum));
                        }
                        NvmlRunningProcsFn::V2Legacy(f2) => {
                            let mut infos = vec![NvmlProcessInfoV1::default(); cap];
                            // SAFETY: valid device_handle + writable vec of `count` V1 (16B) elements matching `_v2`.
                            let rc =
                                unsafe { f2(self.device_handle, &mut count, infos.as_mut_ptr()) };
                            if rc == NVML_ERROR_INSUFFICIENT_SIZE && cap < 4096 {
                                cap = (count as usize).max(cap * 2).min(4096);
                                continue;
                            }
                            if rc != 0 {
                                return (false, None);
                            }
                            let n = (count as usize).min(infos.len());
                            let mut sum = 0u64;
                            let mut found = false;
                            for info in &infos[..n] {
                                if info.pid == _target_pid && info.used_gpu_memory != u64::MAX {
                                    sum = sum.saturating_add(info.used_gpu_memory);
                                    found = true;
                                }
                            }
                            return (true, found.then_some(sum));
                        }
                    }
                }
            };
            let (c_ok, c_val) = query_list(self.get_compute_processes);
            let (g_ok, g_val) = query_list(self.get_graphics_processes);
            if !c_ok && !g_ok {
                return None;
            }
            match (c_val, g_val) {
                (Some(c), Some(g)) if c == g => Some(c),
                (Some(c), Some(g)) => Some(c.saturating_add(g)),
                (Some(v), None) | (None, Some(v)) => Some(v),
                // Process not listed on this NVIDIA GPU (e.g. non-NVIDIA Vulkan GPU): allow fdinfo fallback.
                (None, None) => None,
            }
        }
    }

    /// Queries the live GPU SM boost clock in MHz (falling back to graphics clock if SM query fails).
    pub fn query_sm_clock_mhz(&self) -> Option<u32> {
        let f = self.get_clock_info?;
        let mut mhz = 0u32;
        // SAFETY: valid device_handle + u32 out pointer.
        let rc = unsafe { f(self.device_handle, NVML_CLOCK_SM, &mut mhz) };
        if rc == 0 && mhz > 0 {
            return Some(mhz);
        }
        mhz = 0;
        // SAFETY: valid `device_handle` and stack `u32` out-pointer for `NVML_CLOCK_GRAPHICS`.
        let rc_gfx = unsafe { f(self.device_handle, NVML_CLOCK_GRAPHICS, &mut mhz) };
        if rc_gfx == 0 && mhz > 0 {
            Some(mhz)
        } else {
            None
        }
    }

    /// Queries the live GPU memory clock in MHz (`NVML_CLOCK_MEM = 2`).
    pub fn query_mem_clock_mhz(&self) -> Option<u32> {
        let f = self.get_clock_info?;
        let mut mhz = 0u32;
        // SAFETY: valid device_handle + u32 out pointer.
        let rc = unsafe { f(self.device_handle, NVML_CLOCK_MEM, &mut mhz) };
        if rc == 0 && mhz > 0 {
            Some(mhz)
        } else {
            None
        }
    }

    /// Queries the live board power draw in milliwatts (`nvmlDeviceGetPowerUsage`).
    pub fn query_power_mw(&self) -> Option<u32> {
        let f = self.get_power_usage?;
        let mut mw = 0u32;
        // SAFETY: valid device_handle + u32 out pointer.
        let rc = unsafe { f(self.device_handle, &mut mw) };
        if rc == 0 {
            Some(mw)
        } else {
            None
        }
    }

    /// Queries active NVML clock throttle reasons bitmask.
    pub fn query_throttle_reasons(&self) -> Option<u64> {
        let f = self.get_throttle_reasons?;
        let mut mask = 0u64;
        // SAFETY: valid device_handle + u64 out pointer.
        let rc = unsafe { f(self.device_handle, &mut mask) };
        if rc == 0 {
            Some(mask)
        } else {
            None
        }
    }

    /// Captures SM/memory clocks, power draw, and throttle reasons in one snapshot.
    pub fn query_telemetry_snapshot(&self) -> NvmlTelemetrySnapshot {
        let throttle_reasons = self.query_throttle_reasons();
        let throttle_labels = throttle_reasons
            .map(decode_nvml_throttle_reasons)
            .unwrap_or_default();
        NvmlTelemetrySnapshot {
            sm_clock_mhz: self.query_sm_clock_mhz(),
            mem_clock_mhz: self.query_mem_clock_mhz(),
            power_mw: self.query_power_mw(),
            throttle_reasons,
            throttle_labels,
        }
    }
}

#[inline]
pub fn vk_check(res: VkResult, what: &str) -> Result<(), String> {
    if res == VK_SUCCESS {
        Ok(())
    } else {
        Err(format!("Vulkan {} failed with VkResult {}", what, res))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vk_physical_device_features_shader_int64_and_int16_indices_match_spec() {
        assert_eq!(std::mem::size_of::<VkPhysicalDeviceFeatures>(), 55 * 4);
        let mut f = VkPhysicalDeviceFeatures::default();
        assert!(!f.shader_int64());
        assert!(!f.shader_int16());

        // Vulkan spec VkPhysicalDeviceFeatures 0-based VkBool32 indices:
        // shaderInt64 = 40 (byte offset 160), shaderInt16 = 41 (byte offset 164).
        f.set_shader_int64(true);
        assert_eq!(f.words[40], VK_TRUE);
        assert_eq!(f.words[41], VK_FALSE);
        assert_eq!(f.words[49], VK_FALSE);
        assert!(f.shader_int64());
        assert!(!f.shader_int16());

        f.set_shader_int16(true);
        assert_eq!(f.words[41], VK_TRUE);
        assert_eq!(f.words[50], VK_FALSE);
        assert!(f.shader_int16());
    }
}
