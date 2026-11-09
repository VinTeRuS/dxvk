#pragma once

#include <mutex>

#include "dxvk_buffer.h"
#include "dxvk_image.h"
#include "dxvk_sampler.h"

namespace dxvk {

  class DxvkContext;
  
  /**
   * \brief Unbound resources
   * 
   * Creates dummy resources that will be used
   * for descriptor sets when the client API did
   * not bind a compatible resource to a slot.
   */
  class DxvkUnboundResources {
    
  public:
    
    DxvkUnboundResources(DxvkDevice* dev);
    ~DxvkUnboundResources();
    
    /**
     * \brief Dummy buffer handle
     * 
     * Returns a handle to a buffer filled
     * with zeroes. Use for unbound vertex
     * and index buffers.
     * \returns Dummy buffer handle
     */
    VkBuffer bufferHandle();
    
    /**
     * \brief Dummy sampler descriptor
     * 
     * Points to a sampler which was created with
     * reasonable default values. Client APIs may
     * still require different behaviour.
     * \returns Dummy sampler descriptor
     */
    VkSampler samplerHandle();

    /**
     * \brief Dummy image view (Android port)
     *
     * For drivers without VK_EXT_robustness2 null descriptors (Arm's Mali
     * drivers): a 1x1 zero image of a compatible type. The first call for
     * an image type clears it through the given context.
     * \param [in] ctx Context to initialize the image with
     * \param [in] type View type the descriptor expects
     * \returns Dummy image view handle
     */
    VkImageView imageViewHandle(DxvkContext* ctx, VkImageViewType type);

    /**
     * \brief Dummy texel buffer view (Android port)
     *
     * R32_UINT view of the dummy buffer, for drivers without null
     * descriptors.
     * \returns Dummy buffer view handle
     */
    VkBufferView bufferViewHandle();

  private:
    
    DxvkDevice*             m_device;

    std::atomic<VkSampler>  m_samplerHandle = { VK_NULL_HANDLE };
    std::atomic<VkBuffer>   m_bufferHandle  = { VK_NULL_HANDLE };

    dxvk::mutex             m_mutex;
    Rc<DxvkSampler>         m_sampler;
    Rc<DxvkBuffer>          m_buffer;

    std::atomic<VkImageView> m_viewHandles[VK_IMAGE_VIEW_TYPE_CUBE_ARRAY + 1] = { };
    Rc<DxvkImage>           m_images[3];  // 1D, 2D (cube compatible, 6 layers), 3D
    Rc<DxvkImageView>       m_imageViews[3];
    std::atomic<VkBufferView> m_bufferViewHandle = { VK_NULL_HANDLE };
    Rc<DxvkBufferView>      m_bufferView;
    
    Rc<DxvkSampler> createSampler();
    
    Rc<DxvkBuffer> createBuffer();
    
  };
  
}