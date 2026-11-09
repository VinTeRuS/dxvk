#include "dxvk_context.h"
#include "dxvk_device.h"

namespace dxvk {
  
  DxvkUnboundResources::DxvkUnboundResources(DxvkDevice* dev)
  : m_device(dev) {

  }
  
  
  DxvkUnboundResources::~DxvkUnboundResources() {
    
  }


  VkBuffer DxvkUnboundResources::bufferHandle() {
    VkBuffer buffer = m_bufferHandle.load();

    if (likely(buffer != VK_NULL_HANDLE))
      return buffer;

    std::lock_guard lock(m_mutex);
    buffer = m_bufferHandle.load();

    if (buffer)
      return buffer;

    m_buffer = createBuffer();
    buffer = m_buffer->getSliceHandle().handle;

    m_bufferHandle.store(buffer, std::memory_order_release);
    return buffer;
  }


  VkSampler DxvkUnboundResources::samplerHandle() {
    VkSampler sampler = m_samplerHandle.load();

    if (likely(sampler != VK_NULL_HANDLE))
      return sampler;

    std::lock_guard lock(m_mutex);
    sampler = m_samplerHandle.load();

    if (sampler)
      return sampler;

    m_sampler = createSampler();
    sampler = m_sampler->handle();

    m_samplerHandle.store(sampler, std::memory_order_release);
    return sampler;
  }


  VkImageView DxvkUnboundResources::imageViewHandle(DxvkContext* ctx, VkImageViewType type) {
    VkImageView view = m_viewHandles[type].load();

    if (likely(view != VK_NULL_HANDLE))
      return view;

    std::lock_guard lock(m_mutex);
    view = m_viewHandles[type].load();

    if (view)
      return view;

    uint32_t family = (type == VK_IMAGE_VIEW_TYPE_1D || type == VK_IMAGE_VIEW_TYPE_1D_ARRAY) ? 0u
                    : (type == VK_IMAGE_VIEW_TYPE_3D) ? 2u : 1u;

    if (m_images[family] == nullptr) {
      Logger::info(str::format("DxvkUnboundResources: no null descriptors, dummy image for view type ", type));

      DxvkImageCreateInfo info;
      info.type        = family == 0u ? VK_IMAGE_TYPE_1D : family == 2u ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
      info.format      = VK_FORMAT_R8G8B8A8_UNORM;
      info.flags       = family == 1u ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0u;
      info.sampleCount = VK_SAMPLE_COUNT_1_BIT;
      info.extent      = { 1u, 1u, 1u };
      info.numLayers   = family == 1u ? 6u : 1u;
      info.mipLevels   = 1u;
      info.usage       = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
      info.stages      = VK_PIPELINE_STAGE_TRANSFER_BIT | m_device->getShaderPipelineStages();
      info.access      = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
      info.layout      = VK_IMAGE_LAYOUT_GENERAL;
      info.debugName   = "Null image";

      m_images[family] = m_device->createImage(info, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

      DxvkImageViewKey key;
      key.viewType   = family == 0u ? VK_IMAGE_VIEW_TYPE_1D_ARRAY
                     : family == 2u ? VK_IMAGE_VIEW_TYPE_3D : VK_IMAGE_VIEW_TYPE_2D_ARRAY;
      key.usage      = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
      key.format     = info.format;
      key.aspects    = VK_IMAGE_ASPECT_COLOR_BIT;
      key.mipIndex   = 0u;
      key.mipCount   = 1u;
      key.layerIndex = 0u;
      key.layerCount = uint16_t(info.numLayers);
      m_imageViews[family] = m_images[family]->createView(key);

      VkImageSubresourceRange range = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, info.numLayers };
      ctx->initImage(m_images[family], range, VK_IMAGE_LAYOUT_UNDEFINED);
    }

    view = m_imageViews[family]->handle(type);
    m_viewHandles[type].store(view, std::memory_order_release);
    return view;
  }


  VkBufferView DxvkUnboundResources::bufferViewHandle() {
    VkBufferView view = m_bufferViewHandle.load();

    if (likely(view != VK_NULL_HANDLE))
      return view;

    bufferHandle();  // creates the buffer

    std::lock_guard lock(m_mutex);
    view = m_bufferViewHandle.load();

    if (view)
      return view;

    DxvkBufferViewKey key;
    key.format = VK_FORMAT_R32_UINT;
    key.usage  = VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT;
    key.offset = 0u;
    key.size   = m_buffer->info().size;
    m_bufferView = m_buffer->createView(key);

    view = m_bufferView->handle();
    m_bufferViewHandle.store(view, std::memory_order_release);
    return view;
  }


  Rc<DxvkSampler> DxvkUnboundResources::createSampler() {
    DxvkSamplerKey info;
    info.setFilter(VK_FILTER_LINEAR, VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_LINEAR);
    info.setLodRange(-256.0f, 256.0f, 0.0f);
    info.setAddressModes(
      VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
    info.setReduction(VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE);

    return m_device->createSampler(info);
  }
  
  
  Rc<DxvkBuffer> DxvkUnboundResources::createBuffer() {
    DxvkBufferCreateInfo info;
    info.size       = MaxUniformBufferSize;
    info.usage      = VK_BUFFER_USAGE_TRANSFER_DST_BIT
                    | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT
                    | VK_BUFFER_USAGE_INDEX_BUFFER_BIT
                    | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT
                    | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                    | VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT
                    | VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT;

    // Android port: not on drivers without transform feedback (Mali), where the usage bit is invalid
    if (m_device->features().extTransformFeedback.transformFeedback)
      info.usage |= VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT;
    info.stages     = VK_PIPELINE_STAGE_TRANSFER_BIT
                    | m_device->getShaderPipelineStages();
    info.access     = VK_ACCESS_UNIFORM_READ_BIT
                    | VK_ACCESS_SHADER_READ_BIT
                    | VK_ACCESS_SHADER_WRITE_BIT;
    info.debugName  = "Null buffer";
    
    Rc<DxvkBuffer> buffer = m_device->createBuffer(info,
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    std::memset(buffer->mapPtr(0), 0, info.size);
    return buffer;
  }
  
}