/*------------------------------------------------------------------------
 * Vulkan Conformance Tests
 * ------------------------
 *
 * Copyright (c) 2015 The Khronos Group Inc.
 * Copyright (c) 2015 Imagination Technologies Ltd.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 *//*!
 * \file
 * \brief Depth Tests
 *//*--------------------------------------------------------------------*/

#include "vktPipelineDepthLRZTests.hpp"
#include "vktPipelineClearUtil.hpp"
#include "vktPipelineImageUtil.hpp"
#include "vktPipelineVertexUtil.hpp"
#include "vktPipelineReferenceRenderer.hpp"
#include "vktTestCase.hpp"
#include "vktTestCaseUtil.hpp"
#include "vkImageUtil.hpp"
#include "vkMemUtil.hpp"
#include "vkPrograms.hpp"
#include "vkQueryUtil.hpp"
#include "vkRef.hpp"
#include "vkRefUtil.hpp"
#include "vkTypeUtil.hpp"
#include "vkCmdUtil.hpp"
#include "vkObjUtil.hpp"
#include "tcuImageCompare.hpp"
#include "deUniquePtr.hpp"
#include "deStringUtil.hpp"
#include "deMemory.h"

#include <sstream>
#include <vector>
#include <memory>
#include <limits>

namespace vkt
{
namespace pipeline
{

using namespace vk;

namespace
{

bool isSupportedDepthStencilFormat (const InstanceInterface& instanceInterface, VkPhysicalDevice device, VkFormat format)
{
	VkFormatProperties formatProps;

	instanceInterface.getPhysicalDeviceFormatProperties(device, format, &formatProps);

	return (formatProps.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) != 0u;
}

tcu::TestStatus testSupportsDepthStencilFormat (Context& context, VkFormat format)
{
	DE_ASSERT(vk::isDepthStencilFormat(format));

	if (isSupportedDepthStencilFormat(context.getInstanceInterface(), context.getPhysicalDevice(), format))
		return tcu::TestStatus::pass("Format can be used in depth/stencil attachment");
	else
		return tcu::TestStatus::fail("Unsupported depth/stencil attachment format");
}

tcu::TestStatus testSupportsAtLeastOneDepthStencilFormat (Context& context, const std::vector<VkFormat> formats)
{
	std::ostringstream	supportedFormatsMsg;
	bool				pass					= false;

	DE_ASSERT(!formats.empty());

	for (size_t formatNdx = 0; formatNdx < formats.size(); formatNdx++)
	{
		const VkFormat format = formats[formatNdx];

		DE_ASSERT(vk::isDepthStencilFormat(format));

		if (isSupportedDepthStencilFormat(context.getInstanceInterface(), context.getPhysicalDevice(), format))
		{
			pass = true;
			supportedFormatsMsg << vk::getFormatName(format);

			if (formatNdx < formats.size() - 1)
				supportedFormatsMsg << ", ";
		}
	}

	if (pass)
		return tcu::TestStatus::pass(std::string("Supported depth/stencil formats: ") + supportedFormatsMsg.str());
	else
		return tcu::TestStatus::fail("All depth/stencil formats are unsupported");
}

static
void copyImageToBuffer (const DeviceInterface&	vk,
						VkCommandBuffer			cmdBuffer,
						VkImage					image,
						VkBuffer				buffer,
						tcu::IVec2				size,
						VkAccessFlags			srcAccessMask,
						VkImageLayout			oldLayout,
						deUint32				baseLayer,
						deUint32				numLayers,
						VkImageAspectFlags		barrierAspect,
						VkImageAspectFlags		copyAspect)
{
	const VkImageMemoryBarrier	imageBarrier	=
	{
		VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,							// VkStructureType			sType;
		DE_NULL,														// const void*				pNext;
		srcAccessMask,													// VkAccessFlags			srcAccessMask;
		VK_ACCESS_TRANSFER_READ_BIT,									// VkAccessFlags			dstAccessMask;
		oldLayout,														// VkImageLayout			oldLayout;
		VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,							// VkImageLayout			newLayout;
		VK_QUEUE_FAMILY_IGNORED,										// deUint32					srcQueueFamilyIndex;
		VK_QUEUE_FAMILY_IGNORED,										// deUint32					destQueueFamilyIndex;
		image,															// VkImage					image;
		makeImageSubresourceRange(barrierAspect, 0u, 1u, baseLayer, numLayers)	// VkImageSubresourceRange	subresourceRange;
	};

	vk.cmdPipelineBarrier(cmdBuffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0u,
						  0u, DE_NULL, 0u, DE_NULL, 1u, &imageBarrier);

	const VkImageSubresourceLayers	subresource	=
	{
		copyAspect,									// VkImageAspectFlags	aspectMask;
		0u,											// deUint32				mipLevel;
		baseLayer,									// deUint32				baseArrayLayer;
		numLayers									// deUint32				layerCount;
	};

	const VkBufferImageCopy			region		=
	{
		0ull,										// VkDeviceSize					bufferOffset;
		0u,											// deUint32						bufferRowLength;
		0u,											// deUint32						bufferImageHeight;
		subresource,								// VkImageSubresourceLayers		imageSubresource;
		makeOffset3D(0, 0, 0),						// VkOffset3D					imageOffset;
		makeExtent3D(size.x(), size.y(), 1u)		// VkExtent3D					imageExtent;
	};

	vk.cmdCopyImageToBuffer(cmdBuffer, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffer, 1u, &region);

	const VkBufferMemoryBarrier	bufferBarrier =
	{
		VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,	// VkStructureType	sType;
		DE_NULL,									// const void*		pNext;
		VK_ACCESS_TRANSFER_WRITE_BIT,				// VkAccessFlags	srcAccessMask;
		VK_ACCESS_HOST_READ_BIT,					// VkAccessFlags	dstAccessMask;
		VK_QUEUE_FAMILY_IGNORED,					// deUint32			srcQueueFamilyIndex;
		VK_QUEUE_FAMILY_IGNORED,					// deUint32			dstQueueFamilyIndex;
		buffer,										// VkBuffer			buffer;
		0ull,										// VkDeviceSize		offset;
		VK_WHOLE_SIZE								// VkDeviceSize		size;
	};

	vk.cmdPipelineBarrier(cmdBuffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0u,
						  0u, DE_NULL, 1u, &bufferBarrier, 0u, DE_NULL);
}

static
de::MovePtr<tcu::TextureLevel> readDepthAttachment (const vk::DeviceInterface&	vk,
													vk::VkDevice				device,
													vk::VkQueue					queue,
													deUint32					queueFamilyIndex,
													vk::Allocator&				allocator,
													vk::VkImage					image,
													vk::VkFormat				format,
													const tcu::UVec2&			renderSize,
													deUint32					layer,
													vk::VkImageLayout			currentLayout)
{
	Move<VkBuffer>					buffer;
	de::MovePtr<Allocation>			bufferAlloc;
	Move<VkCommandPool>				cmdPool;
	Move<VkCommandBuffer>			cmdBuffer;

	tcu::TextureFormat				retFormat		(tcu::TextureFormat::D, tcu::TextureFormat::CHANNELTYPE_LAST);
	tcu::TextureFormat				bufferFormat	(tcu::TextureFormat::D, tcu::TextureFormat::CHANNELTYPE_LAST);
	const VkImageAspectFlags		barrierAspect	= VK_IMAGE_ASPECT_DEPTH_BIT | (mapVkFormat(format).order == tcu::TextureFormat::DS ? VK_IMAGE_ASPECT_STENCIL_BIT : (VkImageAspectFlagBits)0);

	switch (format)
	{
	case vk::VK_FORMAT_D16_UNORM:
	case vk::VK_FORMAT_D16_UNORM_S8_UINT:
		bufferFormat.type = retFormat.type = tcu::TextureFormat::UNORM_INT16;
		break;
	case vk::VK_FORMAT_D24_UNORM_S8_UINT:
	case vk::VK_FORMAT_X8_D24_UNORM_PACK32:
		retFormat.type = tcu::TextureFormat::UNORM_INT24;
		// vkCmdCopyBufferToImage copies D24 data to 32-bit pixels.
		bufferFormat.type = tcu::TextureFormat::UNSIGNED_INT_24_8_REV;
		break;
	case vk::VK_FORMAT_D32_SFLOAT:
	case vk::VK_FORMAT_D32_SFLOAT_S8_UINT:
		bufferFormat.type = retFormat.type = tcu::TextureFormat::FLOAT;
		break;
	default:
		TCU_FAIL("unrecognized format");
	}

	const VkDeviceSize				pixelDataSize	= renderSize.x() * renderSize.y() * bufferFormat.getPixelSize();
	de::MovePtr<tcu::TextureLevel>	resultLevel		(new tcu::TextureLevel(retFormat, renderSize.x(), renderSize.y()));

	// Create destination buffer
	{
		const VkBufferCreateInfo bufferParams =
		{
			VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,		// VkStructureType		sType;
			DE_NULL,									// const void*			pNext;
			0u,											// VkBufferCreateFlags	flags;
			pixelDataSize,								// VkDeviceSize			size;
			VK_BUFFER_USAGE_TRANSFER_DST_BIT,			// VkBufferUsageFlags	usage;
			VK_SHARING_MODE_EXCLUSIVE,					// VkSharingMode		sharingMode;
			0u,											// deUint32				queueFamilyIndexCount;
			DE_NULL										// const deUint32*		pQueueFamilyIndices;
		};

		buffer		= createBuffer(vk, device, &bufferParams);
		bufferAlloc = allocator.allocate(getBufferMemoryRequirements(vk, device, *buffer), MemoryRequirement::HostVisible);
		VK_CHECK(vk.bindBufferMemory(device, *buffer, bufferAlloc->getMemory(), bufferAlloc->getOffset()));
	}

	// Create command pool and buffer
	cmdPool		= createCommandPool(vk, device, VK_COMMAND_POOL_CREATE_TRANSIENT_BIT, queueFamilyIndex);
	cmdBuffer	= allocateCommandBuffer(vk, device, *cmdPool, VK_COMMAND_BUFFER_LEVEL_PRIMARY);

	beginCommandBuffer(vk, *cmdBuffer);
	copyImageToBuffer(vk, *cmdBuffer, image, *buffer, tcu::IVec2(renderSize.x(), renderSize.y()), VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, currentLayout, layer, 1u, barrierAspect, VK_IMAGE_ASPECT_DEPTH_BIT);
	endCommandBuffer(vk, *cmdBuffer);

	submitCommandsAndWait(vk, device, queue, cmdBuffer.get());

	// Read buffer data
	invalidateAlloc(vk, device, *bufferAlloc);
	tcu::copy(*resultLevel, tcu::ConstPixelBufferAccess(bufferFormat, resultLevel->getSize(), bufferAlloc->getHostPtr()));

	return resultLevel;
}

struct DepthContext
{
	const tcu::UVec2				m_renderSize;
	std::vector<VkImageCreateInfo>	imageInfos;
	Move<VkCommandPool>				cmdPool;
	std::vector<Move<VkImage>>		depthImages;
};


class DepthOp
{
public:

	virtual void recordCommands(vkt::Context& context, DepthContext& depthCtx, vk::VkCommandBuffer cmdBuffer) = 0;
	virtual void referenceCommand(std::map<std::pair<uint32_t, uint32_t>, std::unique_ptr<ReferenceRenderer>>& refRenderers) = 0;
};

class ClearDepthImg : public DepthOp
{
public:

	ClearDepthImg(uint32_t depthAtt, uint32_t baseArrayLayer, float depthValue)
		: depthAtt(depthAtt)
		, baseArrayLayer(baseArrayLayer)
		, depthValue(depthValue)
		{}

	void recordCommands(vkt::Context& context, DepthContext& depthCtx, vk::VkCommandBuffer cmdBuffer) override
	{
		const DeviceInterface&			vk					= context.getDeviceInterface();
		const deUint32					queueFamilyIndex	= context.getUniversalQueueFamilyIndex();
		const VkClearDepthStencilValue	clearValue			= makeClearValueDepthStencil(depthValue, 0).depthStencil;
		const auto						aspectMask			= vk::VK_IMAGE_ASPECT_DEPTH_BIT;
		auto& image = depthCtx.depthImages[depthAtt].get();

		const VkImageSubresourceRange	subresourceRange	=
		{
			aspectMask,	// VkImageAspectFlags	aspectMask
			0u,			// deUint32				baseMipLevel
			1u,			// deUint32				levelCount
			baseArrayLayer,			// deUint32				baseArrayLayer
			1u			// deUint32				layerCount
		};

		const VkImageMemoryBarrier		preImageBarrier		=
		{
			vk::VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,		// VkStructureType			sType;
			DE_NULL,									// const void*				pNext;
			vk::VK_ACCESS_TRANSFER_WRITE_BIT | vk::VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,											// VkAccessFlags			srcAccessMask;
			vk::VK_ACCESS_TRANSFER_WRITE_BIT,				// VkAccessFlags			dstAccessMask;
			vk::VK_IMAGE_LAYOUT_GENERAL,									// VkImageLayout			oldLayout;
			vk::VK_IMAGE_LAYOUT_GENERAL,		// VkImageLayout			newLayout;
			queueFamilyIndex,							// deUint32					srcQueueFamilyIndex;
			queueFamilyIndex,							// deUint32					dstQueueFamilyIndex;
			image,										// VkImage					image;
			subresourceRange							// VkImageSubresourceRange	subresourceRange;
		};

		const VkImageMemoryBarrier		postImageBarrier	=
		{
			vk::VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,		// VkStructureType			sType;
			DE_NULL,									// const void*				pNext;
			vk::VK_ACCESS_TRANSFER_WRITE_BIT,				// VkAccessFlags			srcAccessMask;
			vk::VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | vk::VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | vk::VK_ACCESS_TRANSFER_WRITE_BIT | vk::VK_ACCESS_TRANSFER_READ_BIT,								// VkAccessFlags			dstAccessMask;
			vk::VK_IMAGE_LAYOUT_GENERAL,		// VkImageLayout			oldLayout;
			vk::VK_IMAGE_LAYOUT_GENERAL,									// VkImageLayout			newLayout;
			queueFamilyIndex,							// deUint32					srcQueueFamilyIndex;
			queueFamilyIndex,							// deUint32					dstQueueFamilyIndex;
			image,										// VkImage					image;
			subresourceRange							// VkImageSubresourceRange	subresourceRange;
		};

		vk.cmdPipelineBarrier(cmdBuffer,
							vk::VK_PIPELINE_STAGE_TRANSFER_BIT | vk::VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | vk::VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
							vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
							(VkDependencyFlags)0,
							0, (const VkMemoryBarrier*)DE_NULL,
							0, (const VkBufferMemoryBarrier*)DE_NULL,
							1, &preImageBarrier);
		vk.cmdClearDepthStencilImage(cmdBuffer, image, vk::VK_IMAGE_LAYOUT_GENERAL, &clearValue, 1, &subresourceRange);
		vk.cmdPipelineBarrier(cmdBuffer,
							vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
							vk::VK_PIPELINE_STAGE_TRANSFER_BIT | vk::VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | vk::VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
							(VkDependencyFlags)0,
							0, (const VkMemoryBarrier*)DE_NULL,
							0, (const VkBufferMemoryBarrier*)DE_NULL,
							1, &postImageBarrier);
	}

	void referenceCommand(std::map<std::pair<uint32_t, uint32_t>, std::unique_ptr<ReferenceRenderer>>& refRenderers) override
	{
		refRenderers.at({depthAtt, baseArrayLayer})->depthClear(depthValue);
	}

	uint32_t depthAtt;
	uint32_t baseArrayLayer;
	float depthValue;
};

class CopyDepthImg : public DepthOp
{
public:

	CopyDepthImg(uint32_t depthAttSrc, uint32_t depthAttDst, uint32_t baseArrayLayerSrc, uint32_t baseArrayLayerDst, uint32_t layerCount)
		: depthAttSrc(depthAttSrc)
		, depthAttDst(depthAttDst)
		, baseArrayLayerSrc(baseArrayLayerSrc)
		, baseArrayLayerDst(baseArrayLayerDst)
		, layerCount(layerCount)
		{}

	void recordCommands(vkt::Context& context, DepthContext& depthCtx, vk::VkCommandBuffer cmdBuffer) override
	{
		const DeviceInterface&			vk					= context.getDeviceInterface();
		const deUint32					queueFamilyIndex	= context.getUniversalQueueFamilyIndex();
		auto& srcImage = depthCtx.depthImages[depthAttSrc].get();
		auto& dstImage = depthCtx.depthImages[depthAttDst].get();

		const vk::VkImageSubresourceRange	subresourceRangeSrc	=
		{
			vk::VK_IMAGE_ASPECT_DEPTH_BIT,	// VkImageAspectFlags	aspectMask
			0u,								// uint32_t				baseMipLevel
			1u,								// uint32_t				levelCount
			baseArrayLayerSrc,				// uint32_t				baseArrayLayer
			layerCount,						// uint32_t				layerCount
		};

		const vk::VkImageSubresourceRange	subresourceRangeDst	=
		{
			vk::VK_IMAGE_ASPECT_DEPTH_BIT,	// VkImageAspectFlags	aspectMask
			0u,								// uint32_t				baseMipLevel
			1u,								// uint32_t				levelCount
			baseArrayLayerDst,				// uint32_t				baseArrayLayer
			layerCount,						// uint32_t				layerCount
		};

		const vk::VkImageMemoryBarrier		preImageBarriers[]	=
		{
			// source image
			{
				vk::VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,		// VkStructureType			sType;
				DE_NULL,										// const void*				pNext;
				vk::VK_ACCESS_TRANSFER_WRITE_BIT | vk::VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,				// VkAccessFlags			srcAccessMask;
				vk::VK_ACCESS_TRANSFER_READ_BIT,				// VkAccessFlags			dstAccessMask;
				vk::VK_IMAGE_LAYOUT_GENERAL,					// VkImageLayout			oldLayout;
				vk::VK_IMAGE_LAYOUT_GENERAL,					// VkImageLayout			newLayout;
				queueFamilyIndex,								// deUint32					srcQueueFamilyIndex;
				queueFamilyIndex,								// deUint32					dstQueueFamilyIndex;
				srcImage,										// VkImage					image;
				subresourceRangeSrc								// VkImageSubresourceRange	subresourceRange;
			},
			// destination image
			{
				vk::VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,		// VkStructureType			sType;
				DE_NULL,										// const void*				pNext;
				vk::VK_ACCESS_TRANSFER_READ_BIT | vk::VK_ACCESS_TRANSFER_WRITE_BIT | vk::VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | vk::VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT,												// VkAccessFlags			srcAccessMask;
				vk::VK_ACCESS_TRANSFER_WRITE_BIT,				// VkAccessFlags			dstAccessMask;
				vk::VK_IMAGE_LAYOUT_GENERAL,					// VkImageLayout			oldLayout;
				vk::VK_IMAGE_LAYOUT_GENERAL,					// VkImageLayout			newLayout;
				queueFamilyIndex,								// deUint32					srcQueueFamilyIndex;
				queueFamilyIndex,								// deUint32					dstQueueFamilyIndex;
				dstImage,										// VkImage					image;
				subresourceRangeDst								// VkImageSubresourceRange	subresourceRange;
			}
		};

		const vk::VkImageMemoryBarrier		postImgBarrier		=
		{
			vk::VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,		// VkStructureType			sType;
			DE_NULL,										// const void*				pNext;
			vk::VK_ACCESS_TRANSFER_WRITE_BIT,				// VkAccessFlags			srcAccessMask;
			vk::VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | vk::VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | vk::VK_ACCESS_TRANSFER_WRITE_BIT | vk::VK_ACCESS_TRANSFER_READ_BIT, // VkAccessFlags			dstAccessMask;
			vk::VK_IMAGE_LAYOUT_GENERAL,					// VkImageLayout			oldLayout;
			vk::VK_IMAGE_LAYOUT_GENERAL,									// VkImageLayout			newLayout;
			queueFamilyIndex,								// deUint32					srcQueueFamilyIndex;
			queueFamilyIndex,								// deUint32					dstQueueFamilyIndex;
			dstImage,										// VkImage					image;
			subresourceRangeDst								// VkImageSubresourceRange	subresourceRange;
		};

		const vk::VkImageSubresourceLayers	subresourceLayersSrc	=
		{
			vk::VK_IMAGE_ASPECT_DEPTH_BIT,	// VkImageAspectFlags	aspectMask;
			0u,								// deUint32				mipLevel;
			baseArrayLayerSrc,								// deUint32				baseArrayLayer;
			layerCount								// deUint32				layerCount;
		};

		const vk::VkImageSubresourceLayers	subresourceLayersDst	=
		{
			vk::VK_IMAGE_ASPECT_DEPTH_BIT,	// VkImageAspectFlags	aspectMask;
			0u,								// deUint32				mipLevel;
			baseArrayLayerDst,								// deUint32				baseArrayLayer;
			layerCount								// deUint32				layerCount;
		};

		const vk::VkImageCopy				copyImageRegion		=
		{
			subresourceLayersSrc,		// VkImageSubresourceCopy	srcSubresource;
			{ 0, 0, 0 },			// VkOffset3D				srcOffset;
			subresourceLayersDst,		// VkImageSubresourceCopy	destSubresource;
			{ 0, 0, 0 },			// VkOffset3D				destOffset;
			{ depthCtx.m_renderSize.x(), depthCtx.m_renderSize.y(), 1u },	// VkExtent3D				extent;
		};

		vk.cmdPipelineBarrier(cmdBuffer,
							vk::VK_PIPELINE_STAGE_TRANSFER_BIT | vk::VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | vk::VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
							vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
							(vk::VkDependencyFlags)0,
							0, (const vk::VkMemoryBarrier*)DE_NULL,
							0, (const vk::VkBufferMemoryBarrier*)DE_NULL,
							DE_LENGTH_OF_ARRAY(preImageBarriers), preImageBarriers);
		vk.cmdCopyImage(cmdBuffer, srcImage, vk::VK_IMAGE_LAYOUT_GENERAL, dstImage, vk::VK_IMAGE_LAYOUT_GENERAL, 1u, &copyImageRegion);
		vk.cmdPipelineBarrier(cmdBuffer,
							vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
							vk::VK_PIPELINE_STAGE_TRANSFER_BIT | vk::VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | vk::VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
							(vk::VkDependencyFlags)0,
							0, (const vk::VkMemoryBarrier*)DE_NULL,
							0, (const vk::VkBufferMemoryBarrier*)DE_NULL,
							1, &postImgBarrier);
	}

	void referenceCommand(std::map<std::pair<uint32_t, uint32_t>, std::unique_ptr<ReferenceRenderer>>& refRenderers) override
	{
		for (uint32_t layerIdx = 0; layerIdx < layerCount; layerIdx++)
		{
			auto& srcRenderer = refRenderers.at({depthAttSrc, baseArrayLayerSrc + layerIdx});
			auto& dstRenderer = refRenderers.at({depthAttDst, baseArrayLayerDst + layerIdx});

			auto srcAccess = srcRenderer->getRawDepthStencilAccess();
			auto dstAccess = dstRenderer->getRawDepthStencilAccess();

			tcu::copy(tcu::getEffectiveDepthStencilAccess(dstAccess, tcu::Sampler::MODE_DEPTH), srcAccess);
		}
	}

	uint32_t depthAttSrc;
	uint32_t depthAttDst;
	uint32_t baseArrayLayerSrc;
	uint32_t baseArrayLayerDst;
	uint32_t layerCount;
};

class DrawCallDepth
{
public:

	DrawCallDepth(VkCompareOp depthOp, bool depthWrite, float depthValue, bool glFragDepth = false)
		: depthOp(depthOp)
		, depthWrite(depthWrite)
		, depthValue(depthValue)
		, glFragDepth(glFragDepth)
		{}

	void recordCommands(vkt::Context& context, DepthContext& depthCtx, vk::VkCommandBuffer cmdBuffer)
	{
		const DeviceInterface&			vk					= context.getDeviceInterface();
		const VkDevice					vkDevice			= context.getDevice();
		const deUint32					queueFamilyIndex	= context.getUniversalQueueFamilyIndex();

		const VkBufferCreateInfo vertexBufferParams =
		{
			VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,		// VkStructureType		sType;
			DE_NULL,									// const void*			pNext;
			0u,											// VkBufferCreateFlags	flags;
			1024u,										// VkDeviceSize			size;
			VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,			// VkBufferUsageFlags	usage;
			VK_SHARING_MODE_EXCLUSIVE,					// VkSharingMode		sharingMode;
			1u,											// deUint32				queueFamilyIndexCount;
			&queueFamilyIndex							// const deUint32*		pQueueFamilyIndices;
		};

		SimpleAllocator		memAlloc(vk, vkDevice, getPhysicalDeviceMemoryProperties(context.getInstanceInterface(), context.getPhysicalDevice()));

		{
			const Vertex4RGBA lowerLeftVertex =
			{
				tcu::Vec4(-1.0f, -1.0f, 0.0f, 1.0f),
				tcu::Vec4(0.0f, 0.0f, 0.0f, 0.0f)
			};
			const Vertex4RGBA upperLeftVertex =
			{
				tcu::Vec4(-1.0f, 1.0f, 0.0f, 1.0f),
				tcu::Vec4(0.0f, 1.0f, 0.0f, 0.0f)
			};
			const Vertex4RGBA lowerRightVertex =
			{
				tcu::Vec4(1.0f, -1.0f, 0.0f, 1.0f),
				tcu::Vec4(1.0f, 0.0f, 0.0f, 0.0f)
			};
			const Vertex4RGBA upperRightVertex =
			{
				tcu::Vec4(1.0f, 1.0f, 0.0f, 1.0f),
				tcu::Vec4(1.0f, 1.0f, 0.0f, 0.0f)
			};

			const Vertex4RGBA vertices[6] =
			{
				lowerLeftVertex,
				lowerRightVertex,
				upperLeftVertex,

				upperLeftVertex,
				lowerRightVertex,
				upperRightVertex
			};

			m_vertices = std::vector<Vertex4RGBA>(vertices, vertices + DE_LENGTH_OF_ARRAY(vertices));
		}
		// m_vertices			= createFullscreenQuad();
		m_vertexBuffer			= createBuffer(vk, vkDevice, &vertexBufferParams);
		m_vertexBufferAllocation= memAlloc.allocate(getBufferMemoryRequirements(vk, vkDevice, *m_vertexBuffer), MemoryRequirement::HostVisible);

		VK_CHECK(vk.bindBufferMemory(vkDevice, *m_vertexBuffer, m_vertexBufferAllocation->getMemory(), m_vertexBufferAllocation->getOffset()));

		// Adjust depths
		for (int quadNdx = 0; quadNdx < 1; quadNdx++)
			for (int vertexNdx = 0; vertexNdx < 6; vertexNdx++)
			{
				if (!glFragDepth)
					m_vertices[quadNdx * 6 + vertexNdx].position.z() = depthValue;
				else
					m_vertices[quadNdx * 6 + vertexNdx].color.x() = depthValue;
			}

		// Load vertices into vertex buffer
		deMemcpy(m_vertexBufferAllocation->getHostPtr(), m_vertices.data(), m_vertices.size() * sizeof(Vertex4RGBA));
		flushAlloc(vk, vkDevice, *m_vertexBufferAllocation);

		VkDeviceSize vertexBufferOffset = 0;
		vk.cmdBindVertexBuffers(cmdBuffer, 0, 1, &m_vertexBuffer.get(), &vertexBufferOffset);

		vk.cmdSetDepthWriteEnable(cmdBuffer, depthWrite);
		vk.cmdSetDepthCompareOp(cmdBuffer, depthOp);

		vk.cmdDraw(cmdBuffer, 6, 1, 0, 0);
	}

	void referenceCommand(ReferenceRenderer* refRenderer, rr::RenderState& state)
	{
		state.fragOps.depthMask = depthWrite;
		state.fragOps.depthFunc = mapVkCompareOp(depthOp);

		for (int quadNdx = 0; quadNdx < 1; quadNdx++) {
			for (int vertexNdx = 0; vertexNdx < 6; vertexNdx++) {
				m_vertices[quadNdx * 6 + vertexNdx].position.z() = depthValue;
			}
		}

		refRenderer->draw(state,
						rr::PRIMITIVETYPE_TRIANGLES,
						std::vector<Vertex4RGBA>(m_vertices.begin(), m_vertices.begin() + 6));
	}

	VkCompareOp depthOp;
	bool depthWrite;
	float depthValue;
	bool glFragDepth;

private:
	std::vector<Vertex4RGBA>			m_vertices;
	de::MovePtr<Allocation>				m_vertexBufferAllocation;
	Move<VkBuffer>						m_vertexBuffer;
};

class SubpassDepth
{
public:
	vk::VkSubpassContents contents;
	uint32_t depthAttachmentIdx;
	std::vector<std::shared_ptr<DrawCallDepth>> drawCalls;
};

struct RenderpassAttachment
{
public:
	uint32_t attachment;
	VkAttachmentLoadOp loadOp;
	VkAttachmentStoreOp storeOp;
	float depthClearVal;
	uint32_t baseArrayLayer;
	uint32_t layerCount;
};

void beginSecondaryCommandBuffer (const DeviceInterface&	vk,
								  const VkCommandBuffer		commandBuffer,
								  const VkRenderPass		renderPass,
								  const deUint32			subpass,
								  const VkFramebuffer		framebuffer)
{
	const VkCommandBufferInheritanceInfo inheritanceInfo =
	{
		VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO,		// VkStructureType                  sType;
		DE_NULL,												// const void*                      pNext;
		renderPass,												// VkRenderPass                     renderPass;
		subpass,												// uint32_t                         subpass;
		framebuffer,											// VkFramebuffer                    framebuffer;
		VK_FALSE,												// VkBool32                         occlusionQueryEnable;
		(VkQueryControlFlags)0,									// VkQueryControlFlags              queryFlags;
		(VkQueryPipelineStatisticFlags)0,						// VkQueryPipelineStatisticFlags    pipelineStatistics;
	};
	const VkCommandBufferBeginInfo beginInfo =
	{
		VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,		// VkStructureType                          sType;
		DE_NULL,											// const void*                              pNext;
		(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
		|VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT),	// VkCommandBufferUsageFlags                flags;
		&inheritanceInfo,									// const VkCommandBufferInheritanceInfo*    pInheritanceInfo;
	};
	VK_CHECK(vk.beginCommandBuffer(commandBuffer, &beginInfo));
}

class RenderpassDepth : public DepthOp
{
public:

	RenderpassDepth(std::vector<RenderpassAttachment>& attachments, std::vector<SubpassDepth>& subpasses)
		: attachments(attachments)
		, subpasses(subpasses)
		{}

	void recordCommands(vkt::Context& context, DepthContext& depthCtx, vk::VkCommandBuffer cmdBuffer)
	{
		const DeviceInterface&			vk					= context.getDeviceInterface();
		const VkDevice					vkDevice			= context.getDevice();
		const VkComponentMapping		componentMappingRGBA= { VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_G, VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_A };
		const deUint32					queueFamilyIndex	= context.getUniversalQueueFamilyIndex();

		bool hasColor = false;

		std::vector<vk::VkImageMemoryBarrier> preBarriers;
		for (auto& att : attachments)
		{
			const vk::VkImageSubresourceRange	subresourceRange	=
			{
				vk::VK_IMAGE_ASPECT_DEPTH_BIT,	// VkImageAspectFlags	aspectMask
				0u,								// uint32_t				baseMipLevel
				1u,								// uint32_t				levelCount
				att.baseArrayLayer,					// uint32_t				baseArrayLayer
				att.layerCount,						// uint32_t				layerCount
			};

			preBarriers.push_back(vk::VkImageMemoryBarrier {
				vk::VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,		// VkStructureType			sType;
				DE_NULL,										// const void*				pNext;
				vk::VK_ACCESS_TRANSFER_WRITE_BIT | vk::VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,				// VkAccessFlags			srcAccessMask;
				vk::VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | vk::VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT,				// VkAccessFlags			dstAccessMask;
				vk::VK_IMAGE_LAYOUT_GENERAL,					// VkImageLayout			oldLayout;
				vk::VK_IMAGE_LAYOUT_GENERAL,					// VkImageLayout			newLayout;
				queueFamilyIndex,								// deUint32					srcQueueFamilyIndex;
				queueFamilyIndex,								// deUint32					dstQueueFamilyIndex;
				depthCtx.depthImages[att.attachment].get(),		// VkImage					image;
				subresourceRange								// VkImageSubresourceRange	subresourceRange;
			});
		}

		vk.cmdPipelineBarrier(cmdBuffer,
					vk::VK_PIPELINE_STAGE_TRANSFER_BIT | vk::VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | vk::VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
					vk::VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | vk::VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
					(vk::VkDependencyFlags)0,
					0, (const vk::VkMemoryBarrier*)DE_NULL,
					0, (const vk::VkBufferMemoryBarrier*)DE_NULL,
					preBarriers.size(), preBarriers.data());


		const VkAttachmentDescription			colorAttachmentDescription			=
		{
			(VkAttachmentDescriptionFlags)0,	// VkAttachmentDescriptionFlags    flags
			VK_FORMAT_R8G8B8A8_UNORM,						// VkFormat                        format
			vk::VK_SAMPLE_COUNT_1_BIT,				// VkSampleCountFlagBits           samples
			vk::VK_ATTACHMENT_LOAD_OP_CLEAR,		// VkAttachmentLoadOp              loadOp
			vk::VK_ATTACHMENT_STORE_OP_STORE,		// VkAttachmentStoreOp             storeOp
			vk::VK_ATTACHMENT_LOAD_OP_DONT_CARE,	// VkAttachmentLoadOp              stencilLoadOp
			vk::VK_ATTACHMENT_STORE_OP_DONT_CARE,	// VkAttachmentStoreOp             stencilStoreOp
			vk::VK_IMAGE_LAYOUT_UNDEFINED,					// VkImageLayout                   initialLayout
			vk::VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL					// VkImageLayout                   finalLayout
		};

		std::vector<vk::VkAttachmentDescription>	attachmentDescriptions;
		// attachmentDescriptions.push_back(colorAttachmentDescription);

		for (auto& att : attachments)
		{
			const VkAttachmentDescription			depthStencilAttachmentDescription	=
			{
				(VkAttachmentDescriptionFlags)0,	// VkAttachmentDescriptionFlags    flags
				depthCtx.imageInfos[att.attachment].format,					// VkFormat                        format
				VK_SAMPLE_COUNT_1_BIT,				// VkSampleCountFlagBits           samples
				att.loadOp,						    // VkAttachmentLoadOp              loadOp
				att.storeOp,		// VkAttachmentStoreOp             storeOp
				att.loadOp,						// VkAttachmentLoadOp              stencilLoadOp
				att.storeOp,		// VkAttachmentStoreOp             stencilStoreOp
				vk::VK_IMAGE_LAYOUT_GENERAL,			// VkImageLayout                   initialLayout
				vk::VK_IMAGE_LAYOUT_GENERAL				// VkImageLayout                   finalLayout
			};

			attachmentDescriptions.push_back(depthStencilAttachmentDescription);
		}

		const VkAttachmentReference				colorAttachmentRef					=
		{
			0u,					// deUint32         attachment
			vk::VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL	// VkImageLayout    layout
		};

		std::vector<VkAttachmentReference> depthRefs;
		for (auto& subpass : subpasses)
		{
			const VkAttachmentReference				depthStencilAttachmentRef			=
			{
				(hasColor ? 1u : 0u) + subpass.depthAttachmentIdx,			// deUint32         attachment
				vk::VK_IMAGE_LAYOUT_GENERAL	// VkImageLayout    layout
			};

			depthRefs.push_back(depthStencilAttachmentRef);
		}

		std::vector<VkSubpassDescription> subpassDescs;

		for (size_t i = 0; i < subpasses.size(); i++)
		{
			const VkSubpassDescription				subpassDescription					=
			{
				(VkSubpassDescriptionFlags)0,							// VkSubpassDescriptionFlags       flags
				vk::VK_PIPELINE_BIND_POINT_GRAPHICS,						// VkPipelineBindPoint             pipelineBindPoint
				0u,														// deUint32                        inputAttachmentCount
				DE_NULL,												// const VkAttachmentReference*    pInputAttachments
				hasColor ? 1u : 0u,										// deUint32                        colorAttachmentCount
				hasColor ? &colorAttachmentRef : DE_NULL,				// const VkAttachmentReference*    pColorAttachments
				DE_NULL,												// const VkAttachmentReference*    pResolveAttachments
				&depthRefs[i],								// const VkAttachmentReference*    pDepthStencilAttachment
				0u,														// deUint32                        preserveAttachmentCount
				DE_NULL													// const deUint32*                 pPreserveAttachments
			};

			subpassDescs.push_back(subpassDescription);
		}

		const VkRenderPassCreateInfo			renderPassInfo						=
		{
			vk::VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,									// VkStructureType                   sType
			DE_NULL,																	// const void*                       pNext
			(VkRenderPassCreateFlags)0,													// VkRenderPassCreateFlags           flags
			(deUint32)attachmentDescriptions.size(),									// deUint32                          attachmentCount
			attachmentDescriptions.size() > 0 ? &attachmentDescriptions[0] : DE_NULL,	// const VkAttachmentDescription*    pAttachments
			(uint32_t)subpassDescs.size(),																			// deUint32                          subpassCount
			subpassDescs.data(),														// const VkSubpassDescription*       pSubpasses
			0u,																			// deUint32                          dependencyCount
			DE_NULL																		// const VkSubpassDependency*        pDependencies
		};

		m_renderPass = vk::createRenderPass(vk, vkDevice, &renderPassInfo);


		// std::vector<Move<vk::VkImageView>>	attachmentBindInfos;

		if (hasColor)
		{
			// const VkImageViewCreateInfo colorAttachmentViewParams =
			// {
			// 	vk::VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,		// VkStructureType			sType;
			// 	DE_NULL,										// const void*				pNext;
			// 	0u,												// VkImageViewCreateFlags	flags;
			// 	*m_colorImage,									// VkImage					image;
			// 	vk::VK_IMAGE_VIEW_TYPE_2D,							// VkImageViewType			viewType;
			// 	m_colorFormat,									// VkFormat					format;
			// 	componentMappingRGBA,							// VkComponentMapping		components;
			// 	{ vk::VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u }	// VkImageSubresourceRange	subresourceRange;
			// };

			// attachmentBindInfos.push_back(*createImageView(vk, vkDevice, &colorAttachmentViewParams));
		}

		for (auto& att : attachments)
		{
			auto depthImageSubresourceRange = makeImageSubresourceRange(vk::VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1, att.baseArrayLayer, att.layerCount);
			const VkImageViewCreateInfo depthAttachmentViewParams =
			{
				vk::VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,		// VkStructureType			sType;
				DE_NULL,										// const void*				pNext;
				0u,												// VkImageViewCreateFlags	flags;
				depthCtx.depthImages[att.attachment].get(),									// VkImage					image;
				vk::VK_IMAGE_VIEW_TYPE_2D,							// VkImageViewType			viewType;
				depthCtx.imageInfos[att.attachment].format,									// VkFormat					format;
				componentMappingRGBA,							// VkComponentMapping		components;
				depthImageSubresourceRange,					// VkImageSubresourceRange	subresourceRange;
			};

			m_attachmentViews.emplace_back(createImageView(vk, vkDevice, &depthAttachmentViewParams));
		}

		std::vector<vk::VkImageView> pAttachments(m_attachmentViews.size());
		for (int imgNdx = 0; imgNdx < m_attachmentViews.size(); ++imgNdx)
			pAttachments[imgNdx] = m_attachmentViews[imgNdx].get();

		const VkFramebufferCreateInfo	framebufferParams	=
		{
			VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,			// VkStructureType				sType;
			DE_NULL,											// const void*					pNext;
			0u,													// VkFramebufferCreateFlags		flags;
			*m_renderPass,										// VkRenderPass					renderPass;
			(deUint32)pAttachments.size(),				// deUint32						attachmentCount;
			pAttachments.data(),							// const VkImageView*			pAttachments;
			(deUint32)depthCtx.m_renderSize.x(),							// deUint32						width;
			(deUint32)depthCtx.m_renderSize.y(),							// deUint32						height;
			1u													// deUint32						layers;
		};

		m_framebuffer = createFramebuffer(vk, vkDevice, &framebufferParams);

		std::vector<VkClearValue>	attachmentClearValues;
		if (hasColor)
			attachmentClearValues.push_back(makeClearValueColor({0,0,0,0}));

		for (auto& att : attachments)
		{
			attachmentClearValues.push_back(makeClearValueDepthStencil(att.depthClearVal, 0));
		}

		std::vector<VkDynamicState> dynamicStates;
		{
			dynamicStates.push_back(VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE);
			dynamicStates.push_back(VK_DYNAMIC_STATE_DEPTH_COMPARE_OP);
		}

		const VkPipelineDynamicStateCreateInfo					dynamicStateCreateInfo			=
		{
			VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,	//	VkStructureType						sType;
			nullptr,												//	const void*							pNext;
			0u,														//	VkPipelineDynamicStateCreateFlags	flags;
			static_cast<uint32_t>(dynamicStates.size()),			//	uint32_t							dynamicStateCount;
			de::dataOrNull(dynamicStates),							//	const VkDynamicState*				pDynamicStates;
		};

		const VkVertexInputBindingDescription				vertexInputBindingDescription
		{
			0u,							// deUint32					binding;
			sizeof(Vertex4RGBA),		// deUint32					strideInBytes;
			VK_VERTEX_INPUT_RATE_VERTEX	// VkVertexInputStepRate	inputRate;
		};

		const VkVertexInputAttributeDescription				vertexInputAttributeDescriptions[2]
		{
			{
				0u,									// deUint32	location;
				0u,									// deUint32	binding;
				VK_FORMAT_R32G32B32A32_SFLOAT,		// VkFormat	format;
				0u									// deUint32	offset;
			},
			{
				1u,									// deUint32	location;
				0u,									// deUint32	binding;
				VK_FORMAT_R32G32B32A32_SFLOAT,		// VkFormat	format;
				DE_OFFSET_OF(Vertex4RGBA, color),	// deUint32	offset;
			}
		};

		const VkPipelineVertexInputStateCreateInfo			vertexInputStateParams
		{
			VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,		// VkStructureType							sType;
			DE_NULL,														// const void*								pNext;
			0u,																// VkPipelineVertexInputStateCreateFlags	flags;
			1u,																// deUint32									vertexBindingDescriptionCount;
			&vertexInputBindingDescription,									// const VkVertexInputBindingDescription*	pVertexBindingDescriptions;
			2u,																// deUint32									vertexAttributeDescriptionCount;
			vertexInputAttributeDescriptions								// const VkVertexInputAttributeDescription*	pVertexAttributeDescriptions;
		};

		VkPipelineDepthStencilStateCreateInfo				depthStencilStateParams
		{
			VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,	// VkStructureType							sType;
			DE_NULL,													// const void*								pNext;
			0u,															// VkPipelineDepthStencilStateCreateFlags	flags;
			true,											// VkBool32									depthTestEnable;
			true,														// VkBool32									depthWriteEnable;
			VK_COMPARE_OP_LESS,											// VkCompareOp								depthCompareOp;
			false,									// VkBool32									depthBoundsTestEnable;
			false,										// VkBool32									stencilTestEnable;
			// VkStencilOpState	front;
			{
				VK_STENCIL_OP_KEEP,		// VkStencilOp	failOp;
				VK_STENCIL_OP_KEEP,		// VkStencilOp	passOp;
				VK_STENCIL_OP_KEEP,		// VkStencilOp	depthFailOp;
				VK_COMPARE_OP_NEVER,	// VkCompareOp	compareOp;
				0u,						// deUint32		compareMask;
				0u,						// deUint32		writeMask;
				0u,						// deUint32		reference;
			},
			// VkStencilOpState	back;
			{
				VK_STENCIL_OP_KEEP,		// VkStencilOp	failOp;
				VK_STENCIL_OP_KEEP,		// VkStencilOp	passOp;
				VK_STENCIL_OP_KEEP,		// VkStencilOp	depthFailOp;
				VK_COMPARE_OP_NEVER,	// VkCompareOp	compareOp;
				0u,						// deUint32		compareMask;
				0u,						// deUint32		writeMask;
				0u,						// deUint32		reference;
			},
			0,											// float									minDepthBounds;
			0,											// float									maxDepthBounds;
		};

		// Make sure rasterization is not disabled when the fragment shader is missing.
		const vk::VkPipelineRasterizationStateCreateInfo rasterizationStateParams
		{
			vk::VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,	//	VkStructureType							sType;
			nullptr,														//	const void*								pNext;
			0u,																//	VkPipelineRasterizationStateCreateFlags	flags;
			VK_FALSE,														//	VkBool32								depthClampEnable;
			VK_FALSE,														//	VkBool32								rasterizerDiscardEnable;
			vk::VK_POLYGON_MODE_FILL,										//	VkPolygonMode							polygonMode;
			vk::VK_CULL_MODE_NONE,											//	VkCullModeFlags							cullMode;
			vk::VK_FRONT_FACE_COUNTER_CLOCKWISE,							//	VkFrontFace								frontFace;
			VK_FALSE,														//	VkBool32								depthBiasEnable;
			0.0f,															//	float									depthBiasConstantFactor;
			0.0f,															//	float									depthBiasClamp;
			0.0f,															//	float									depthBiasSlopeFactor;
			1.0f,															//	float									lineWidth;
		};

		const std::vector<VkViewport>	viewports		{ makeViewport(depthCtx.m_renderSize) };
		const std::vector<VkRect2D>		scissors		{ makeRect2D(depthCtx.m_renderSize) };

		auto vertexShaderModule		= createShaderModule(vk, vkDevice, context.getBinaryCollection().get("color_vert"), 0);
		auto fragmentShaderModule	= createShaderModule(vk, vkDevice, context.getBinaryCollection().get("color_frag"), 0);
		auto fragmentShaderGlFragDepthModule	= createShaderModule(vk, vkDevice, context.getBinaryCollection().get("color_frag_explicit_depth"), 0);

		const VkPipelineLayoutCreateInfo pipelineLayoutParams =
		{
			VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,		// VkStructureType					sType;
			DE_NULL,											// const void*						pNext;
			0u,													// VkPipelineLayoutCreateFlags		flags;
			0u,													// deUint32							setLayoutCount;
			DE_NULL,											// const VkDescriptorSetLayout*		pSetLayouts;
			0u,													// deUint32							pushConstantRangeCount;
			DE_NULL												// const VkPushConstantRange*		pPushConstantRanges;
		};

		auto pipelineLayout = createPipelineLayout(vk, vkDevice, &pipelineLayoutParams);

		m_graphicsPipeline = std::make_shared<GraphicsPipelineWrapper>(vk, vkDevice, PIPELINE_CONSTRUCTION_TYPE_MONOLITHIC);
		m_graphicsPipeline->setDefaultMultisampleState()
									.setDefaultColorBlendState()
									.setDynamicState(&dynamicStateCreateInfo)
									.setupVertexInputStete(&vertexInputStateParams)
									.setupPreRasterizationShaderState(viewports,
																scissors,
																*pipelineLayout,
																*m_renderPass,
																0u,
																*vertexShaderModule,
																&rasterizationStateParams)
									.setupFragmentShaderState(*pipelineLayout,
																*m_renderPass,
																0u,
																*fragmentShaderModule,
																&depthStencilStateParams)
									.setupFragmentOutputState(*m_renderPass)
									.setMonolithicPipelineLayout(*pipelineLayout)
									.buildPipeline();


		m_graphicsPipelineGlFragDepth = std::make_shared<GraphicsPipelineWrapper>(vk, vkDevice, PIPELINE_CONSTRUCTION_TYPE_MONOLITHIC);
		m_graphicsPipelineGlFragDepth->setDefaultMultisampleState()
									.setDefaultColorBlendState()
									.setDynamicState(&dynamicStateCreateInfo)
									.setupVertexInputStete(&vertexInputStateParams)
									.setupPreRasterizationShaderState(viewports,
																scissors,
																*pipelineLayout,
																*m_renderPass,
																0u,
																*vertexShaderModule,
																&rasterizationStateParams)
									.setupFragmentShaderState(*pipelineLayout,
																*m_renderPass,
																0u,
																*fragmentShaderGlFragDepthModule,
																&depthStencilStateParams)
									.setupFragmentOutputState(*m_renderPass)
									.setMonolithicPipelineLayout(*pipelineLayout)
									.buildPipeline();



		beginRenderPass(vk, cmdBuffer, *m_renderPass, *m_framebuffer, makeRect2D(0, 0, depthCtx.m_renderSize.x(), depthCtx.m_renderSize.y()), (deUint32)attachmentClearValues.size(), attachmentClearValues.data(), subpasses[0].contents);

		for (size_t subpassIdx = 0; subpassIdx < subpasses.size(); subpassIdx++)
		{
			auto& subpass = subpasses[subpassIdx];
			if (subpassIdx != 0)
			{
				vk.cmdNextSubpass(cmdBuffer, subpass.contents);
			}

			auto currentCmdBuf = cmdBuffer;

			if (subpass.contents == VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS)
			{
				auto secondaryCmdBuf = allocateCommandBuffer(vk, vkDevice, *depthCtx.cmdPool, VK_COMMAND_BUFFER_LEVEL_SECONDARY);
				beginSecondaryCommandBuffer(vk, *secondaryCmdBuf, *m_renderPass, subpassIdx, *m_framebuffer);
				currentCmdBuf = secondaryCmdBuf.disown();
			}

			for (auto& drawCall : subpass.drawCalls)
			{
				if (drawCall->glFragDepth)
					vk.cmdBindPipeline(currentCmdBuf, VK_PIPELINE_BIND_POINT_GRAPHICS, m_graphicsPipelineGlFragDepth->getPipeline());
				else
					vk.cmdBindPipeline(currentCmdBuf, VK_PIPELINE_BIND_POINT_GRAPHICS, m_graphicsPipeline->getPipeline());

				drawCall->recordCommands(context, depthCtx, currentCmdBuf);
			}

			if (subpass.contents == VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS)
			{
				VK_CHECK(vk.endCommandBuffer(currentCmdBuf));
				vk.cmdExecuteCommands(cmdBuffer, 1, &currentCmdBuf);
			}
		}

		endRenderPass(vk, cmdBuffer);
	}

	void referenceCommand(std::map<std::pair<uint32_t, uint32_t>, std::unique_ptr<ReferenceRenderer>>& refRenderers) override
	{
		for (auto& att : attachments)
		{
			if (att.loadOp != VK_ATTACHMENT_LOAD_OP_CLEAR)
				continue;

			for (uint32_t layerIdx = 0; layerIdx < att.layerCount; layerIdx++)
			{
				refRenderers.at({att.attachment, att.baseArrayLayer + layerIdx})->depthClear(att.depthClearVal);
			}
		}

		for (auto& subpass : subpasses)
		{
			auto& att = attachments[subpass.depthAttachmentIdx];
			auto& refRenderer = refRenderers.at({att.attachment, att.baseArrayLayer});

			// rr::RenderState renderState(refRenderer->getViewportState(), context.getDeviceProperties().limits.subPixelPrecisionBits);
			rr::RenderState renderState(refRenderer->getViewportState(), 4);
			renderState.fragOps.depthTestEnabled = true;

			for (auto& drawCall : subpass.drawCalls)
			{
				drawCall->referenceCommand(refRenderer.get(), renderState);
			}
		}
	}


	std::vector<RenderpassAttachment> attachments;
	std::vector<SubpassDepth> subpasses;


private:
	Move<VkRenderPass>			m_renderPass;
	Move<VkFramebuffer>			m_framebuffer;
	Move<VkImageView>			m_colorAttachmentView;
	std::vector<Move<vk::VkImageView>>	m_attachmentViews;
	std::vector<Move<VkCommandBuffer>>	m_cmdBufs;
	std::shared_ptr<GraphicsPipelineWrapper> m_graphicsPipeline;
	std::shared_ptr<GraphicsPipelineWrapper> m_graphicsPipelineGlFragDepth;
};

class DepthTest : public vkt::TestCase
{
public:
										DepthTest				(tcu::TestContext&					testContext,
																 const std::string&					name,
																 const std::string&					description,
																 std::vector<VkImageCreateInfo>		imageInfos,
																 std::vector<std::shared_ptr<DepthOp>>	ops);
	virtual								~DepthTest				(void);
	virtual void						initPrograms			(SourceCollections& programCollection) const;
	virtual void						checkSupport			(Context& context) const;
	virtual TestInstance*				createInstance			(Context& context) const;

private:
	std::vector<vk::VkImageCreateInfo>	imageInfos;
	std::vector<std::shared_ptr<DepthOp>>	m_ops;
};

class DepthTestInstance : public vkt::TestInstance
{
public:
										DepthTestInstance		(Context&							context,
																 std::vector<vk::VkImageCreateInfo>	imageInfos,
																 std::vector<std::shared_ptr<DepthOp>>	ops);

	virtual								~DepthTestInstance		(void);
	virtual tcu::TestStatus				iterate					(void);

private:
	tcu::TestStatus						verifyImage				(void);

private:
	// const tcu::UVec2					m_renderSize;

	DepthContext							m_depthCtx;
	std::vector<std::shared_ptr<DepthOp>>	m_ops;

	// std::vector<vk::VkImageCreateInfo>	imageInfos;

	Move<VkImage>						m_colorImage;
	de::MovePtr<Allocation>				m_colorImageAlloc;
	// std::vector<Move<VkImage>>			depthImages;
	std::vector<de::MovePtr<Allocation>>m_depthImageAllocs;
	// Move<VkImageView>					m_colorAttachmentView;
	// Move<VkImageView>					m_depthAttachmentView;

	// Move<VkShaderModule>				m_vertexShaderModule;
	// Move<VkShaderModule>				m_fragmentShaderModule;

	Move<VkPipelineLayout>				m_pipelineLayout;
	// GraphicsPipelineWrapper				m_graphicsPipeline;

	Move<VkCommandPool>					m_cmdPool;
	Move<VkCommandBuffer>				m_cmdBuffer;
};

DepthTest::DepthTest (tcu::TestContext&					testContext,
					  const std::string&				name,
					  const std::string&				description,
					  std::vector<vk::VkImageCreateInfo>	imageInfos,
					  std::vector<std::shared_ptr<DepthOp>>	ops)
	: vkt::TestCase					(testContext, name, description)
	, imageInfos(imageInfos)
	, m_ops(ops)
{
}

DepthTest::~DepthTest (void)
{
}

void DepthTest::checkSupport (Context& context) const
{
	for (auto& imageInfo : imageInfos)
	{
		if (!isSupportedDepthStencilFormat(context.getInstanceInterface(), context.getPhysicalDevice(), imageInfo.format))
			throw tcu::NotSupportedError(std::string("Unsupported depth/stencil format: ") + getFormatName(imageInfo.format));
	}

}

TestInstance* DepthTest::createInstance (Context& context) const
{
	return new DepthTestInstance(context, imageInfos, m_ops);
}

void DepthTest::initPrograms (SourceCollections& programCollection) const
{
	if (true)
	{
		programCollection.glslSources.add("color_vert") << glu::VertexSource(
			"#version 310 es\n"
			"layout(location = 0) in vec4 position;\n"
			"layout(location = 1) in vec4 color;\n"
			"layout(location = 0) out highp vec4 vtxColor;\n"
			"void main (void)\n"
			"{\n"
			"	gl_Position = position;\n"
			"	vtxColor = color;\n"
			"}\n");

		programCollection.glslSources.add("color_frag") << glu::FragmentSource(
			"#version 310 es\n"
			"layout(location = 0) in highp vec4 vtxColor;\n"
			"//layout(location = 0) out highp vec4 fragColor;\n"
			"void main (void)\n"
			"{\n"
			"	//fragColor = vtxColor;\n"
			"}\n");

		programCollection.glslSources.add("color_frag_explicit_depth") << glu::FragmentSource(
			"#version 310 es\n"
			"layout(location = 0) in highp vec4 vtxColor;\n"
			"void main (void)\n"
			"{\n"
			"	gl_FragDepth = vtxColor.r;\n"
			"}\n");
	}
	else
	{
		programCollection.glslSources.add("color_vert") << glu::VertexSource(
			"#version 310 es\n"
			"layout(location = 0) in vec4 position;\n"
			"layout(location = 1) in vec4 color;\n"
			"void main (void)\n"
			"{\n"
			"	gl_Position = position;\n"
			"}\n");
	}
}

DepthTestInstance::DepthTestInstance (Context&							context,
									  std::vector<VkImageCreateInfo>	imageInfos,
					  				  std::vector<std::shared_ptr<DepthOp>> ops)
	: vkt::TestInstance				(context)
	, m_depthCtx{
		tcu::UVec2(128, 128),
		imageInfos,
		{}
	}
	, m_ops(ops)
{
	const DeviceInterface&		vk						= context.getDeviceInterface();
	const VkDevice				vkDevice				= context.getDevice();
	const deUint32				queueFamilyIndex		= context.getUniversalQueueFamilyIndex();
	SimpleAllocator				memAlloc				(vk, vkDevice, getPhysicalDeviceMemoryProperties(context.getInstanceInterface(), context.getPhysicalDevice()));
	const VkComponentMapping	componentMappingRGBA	= { VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_G, VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_A };

	// Copy depth operators
	// deMemcpy(m_depthCompareOps, depthCompareOps, sizeof(VkCompareOp) * DepthTest::QUAD_COUNT);

	// Create color image
	if (true)
	{
		const VkImageCreateInfo colorImageParams =
		{
			VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,										// VkStructureType			sType;
			DE_NULL,																	// const void*				pNext;
			0u,																			// VkImageCreateFlags		flags;
			VK_IMAGE_TYPE_2D,															// VkImageType				imageType;
			VK_FORMAT_R8G8B8A8_UNORM,																// VkFormat					format;
			{ m_depthCtx.m_renderSize.x(),m_depthCtx. m_renderSize.y(), 1u },									// VkExtent3D				extent;
			1u,																			// deUint32					mipLevels;
			1u,																			// deUint32					arrayLayers;
			VK_SAMPLE_COUNT_1_BIT,														// VkSampleCountFlagBits	samples;
			VK_IMAGE_TILING_OPTIMAL,													// VkImageTiling			tiling;
			VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,		// VkImageUsageFlags		usage;
			VK_SHARING_MODE_EXCLUSIVE,													// VkSharingMode			sharingMode;
			0u,																			// deUint32					queueFamilyIndexCount;
			DE_NULL,															// const deUint32*			pQueueFamilyIndices;
			VK_IMAGE_LAYOUT_UNDEFINED,													// VkImageLayout			initialLayout;
		};

		m_colorImage			= createImage(vk, vkDevice, &colorImageParams);

		// Allocate and bind color image memory
		m_colorImageAlloc		= memAlloc.allocate(getImageMemoryRequirements(vk, vkDevice, *m_colorImage), MemoryRequirement::Any);
		VK_CHECK(vk.bindImageMemory(vkDevice, *m_colorImage, m_colorImageAlloc->getMemory(), m_colorImageAlloc->getOffset()));
	}

	for (auto& createInfo : m_depthCtx.imageInfos)
	{
		createInfo.samples = vk::VK_SAMPLE_COUNT_1_BIT;
		createInfo.extent = { m_depthCtx.m_renderSize.x(), m_depthCtx.m_renderSize.y(), 1u };

		auto depthImage = createImage(vk, vkDevice, &createInfo);
		auto depthImageAlloc = memAlloc.allocate(getImageMemoryRequirements(vk, vkDevice, *depthImage), MemoryRequirement::Any);
		VK_CHECK(vk.bindImageMemory(vkDevice, *depthImage, depthImageAlloc->getMemory(), depthImageAlloc->getOffset()));

		m_depthCtx.depthImages.push_back(std::move(depthImage));
		m_depthImageAllocs.emplace_back(depthImageAlloc);
	}

	// Create command pool
	m_depthCtx.cmdPool = createCommandPool(vk, vkDevice, VK_COMMAND_POOL_CREATE_TRANSIENT_BIT, queueFamilyIndex);

	// Create command buffer
	{
		m_cmdBuffer = allocateCommandBuffer(vk, vkDevice, *m_depthCtx.cmdPool, VK_COMMAND_BUFFER_LEVEL_PRIMARY);

		beginCommandBuffer(vk, *m_cmdBuffer, 0u);

		for (auto& op : m_ops)
		{
			op->recordCommands(context, m_depthCtx, *m_cmdBuffer);
		}

		endCommandBuffer(vk, *m_cmdBuffer);
	}
}

DepthTestInstance::~DepthTestInstance (void)
{
}

tcu::TestStatus DepthTestInstance::iterate (void)
{
	const DeviceInterface&		vk			= m_context.getDeviceInterface();
	const VkDevice				vkDevice	= m_context.getDevice();
	const VkQueue				queue		= m_context.getUniversalQueue();

	submitCommandsAndWait(vk, vkDevice, queue, m_cmdBuffer.get());

	return verifyImage();
}

tcu::TestStatus DepthTestInstance::verifyImage (void)
{
	const DeviceInterface&			vk					= m_context.getDeviceInterface();
	const VkDevice					vkDevice			= m_context.getDevice();
	const VkQueue					queue				= m_context.getUniversalQueue();
	const deUint32					queueFamilyIndex	= m_context.getUniversalQueueFamilyIndex();
	SimpleAllocator					allocator			(vk, vkDevice, getPhysicalDeviceMemoryProperties(m_context.getInstanceInterface(), m_context.getPhysicalDevice()));
	const tcu::TextureFormat		tcuColorFormat	= mapVkFormat(VK_FORMAT_R8G8B8A8_UNORM);
	const ColorVertexShader			vertexShader;
	bool							depthCompareOk	= true;

	std::map<std::pair<uint32_t, uint32_t>, std::unique_ptr<ReferenceRenderer>> refRenderers;

	for (uint32_t attIdx = 0; attIdx < m_depthCtx.imageInfos.size(); attIdx++)
	{
		for (uint32_t layerIdx = 0; layerIdx < m_depthCtx.imageInfos[attIdx].arrayLayers; layerIdx++)
		{
			const tcu::TextureFormat	tcuDepthFormat	= mapVkFormat(m_depthCtx.imageInfos[attIdx].format);
			const ColorFragmentShader*	fragmentShader	= new ColorFragmentShader(tcuColorFormat, tcuDepthFormat, false);
			const rr::Program*			program			= new rr::Program(&vertexShader, fragmentShader);
			refRenderers[std::make_pair(attIdx,layerIdx)] = std::unique_ptr<ReferenceRenderer>(new ReferenceRenderer(m_depthCtx.m_renderSize.x(), m_depthCtx.m_renderSize.y(), 1, tcuColorFormat, tcuDepthFormat, program));
		}
	}

	for (auto& op : m_ops)
	{
		op->referenceCommand(refRenderers);
	}

	for (uint32_t attIdx = 0; attIdx < m_depthCtx.imageInfos.size(); attIdx++)
	{
		for (uint32_t layerIdx = 0; layerIdx < m_depthCtx.imageInfos[attIdx].arrayLayers; layerIdx++)
		{
			// const tcu::TextureFormat	tcuDepthFormat	= mapVkFormat(m_depthCtx.imageInfos[attIdx].format);
			de::MovePtr<tcu::TextureLevel> result = readDepthAttachment(vk, vkDevice, queue, queueFamilyIndex, allocator, m_depthCtx.depthImages[attIdx].get(), m_depthCtx.imageInfos[attIdx].format, m_depthCtx.m_renderSize, layerIdx, VK_IMAGE_LAYOUT_GENERAL);
			{
				de::MovePtr<tcu::TextureLevel>	convertedReferenceLevel;
				tcu::Maybe<tcu::TextureFormat>	convertedFormat;

				auto& refRenderer = refRenderers.at(std::make_pair(attIdx, layerIdx));

				if (refRenderer->getDepthStencilAccess().getFormat().type == tcu::TextureFormat::UNSIGNED_INT_24_8_REV)
				{
					convertedFormat = tcu::TextureFormat(tcu::TextureFormat::D, tcu::TextureFormat::UNORM_INT24);
				}
				else if (refRenderer->getDepthStencilAccess().getFormat().type == tcu::TextureFormat::UNSIGNED_INT_16_8_8)
				{
					convertedFormat = tcu::TextureFormat(tcu::TextureFormat::D, tcu::TextureFormat::UNORM_INT16);
				}
				else if (refRenderer->getDepthStencilAccess().getFormat().type == tcu::TextureFormat::FLOAT_UNSIGNED_INT_24_8_REV)
				{
					convertedFormat = tcu::TextureFormat(tcu::TextureFormat::D, tcu::TextureFormat::FLOAT);
				}

				if (convertedFormat)
				{
					convertedReferenceLevel = de::MovePtr<tcu::TextureLevel>(new tcu::TextureLevel(*convertedFormat, refRenderer->getDepthStencilAccess().getSize().x(), refRenderer->getDepthStencilAccess().getSize().y()));
					tcu::copy(convertedReferenceLevel->getAccess(), refRenderer->getDepthStencilAccess());
				}

				float depthThreshold = 0.0f;

				if (tcu::getTextureChannelClass(result->getFormat().type) == tcu::TEXTURECHANNELCLASS_UNSIGNED_FIXED_POINT)
				{
					const tcu::IVec4	formatBits = tcu::getTextureFormatBitDepth(result->getFormat());
					depthThreshold = 1.0f / static_cast<float>((1 << formatBits[0]) - 1);
				}
				else if (tcu::getTextureChannelClass(result->getFormat().type) == tcu::TEXTURECHANNELCLASS_FLOATING_POINT)
				{
					depthThreshold = std::numeric_limits<float>::epsilon();
				}
				else
					TCU_FAIL("unrecognized format type class");

				depthCompareOk = depthCompareOk && tcu::floatThresholdCompare(m_context.getTestContext().getLog(),
															"DepthImageCompare",
															"Depth image comparison",
															convertedReferenceLevel ? convertedReferenceLevel->getAccess() : refRenderer->getDepthStencilAccess(),
															result->getAccess(),
															tcu::Vec4(depthThreshold, 0.0f, 0.0f, 0.0f),
															tcu::COMPARE_LOG_RESULT);
			}
		}
	}

	if (depthCompareOk)
		return tcu::TestStatus::pass("Result image matches reference");
	else
		return tcu::TestStatus::fail("Image mismatch");
}

std::string getFormatCaseName (const VkFormat format)
{
	const std::string	fullName	= getFormatName(format);

	DE_ASSERT(de::beginsWith(fullName, "VK_FORMAT_"));

	return de::toLower(fullName.substr(10));
}

// std::string	getCompareOpsName (const VkCompareOp quadDepthOps[DepthTest::QUAD_COUNT])
// {
// 	std::ostringstream name;

// 	for (int quadNdx = 0; quadNdx < DepthTest::QUAD_COUNT; quadNdx++)
// 	{
// 		const std::string	fullOpName	= getCompareOpName(quadDepthOps[quadNdx]);

// 		DE_ASSERT(de::beginsWith(fullOpName, "VK_COMPARE_OP_"));

// 		name << de::toLower(fullOpName.substr(14));

// 		if (quadNdx < DepthTest::QUAD_COUNT - 1)
// 			name << "_";
// 	}

// 	return name.str();
// }

// std::string	getCompareOpsDescription (const VkCompareOp quadDepthOps[DepthTest::QUAD_COUNT])
// {
// 	std::ostringstream desc;
// 	desc << "Draws " << DepthTest::QUAD_COUNT << " quads with depth compare ops: ";

// 	for (int quadNdx = 0; quadNdx < DepthTest::QUAD_COUNT; quadNdx++)
// 	{
// 		desc << getCompareOpName(quadDepthOps[quadNdx]) << " at depth " << DepthTest::quadDepths[quadNdx];

// 		if (quadNdx < DepthTest::QUAD_COUNT - 1)
// 			desc << ", ";
// 	}
// 	return desc.str();
// }


} // anonymous

tcu::TestCaseGroup* createDepthLRZTests (tcu::TestContext& testCtx, PipelineConstructionType pipelineConstructionType)
{
	const VkFormat			depthFormats[]						=
	{
		VK_FORMAT_D16_UNORM,
		VK_FORMAT_X8_D24_UNORM_PACK32,
		VK_FORMAT_D32_SFLOAT,
		VK_FORMAT_D16_UNORM_S8_UINT,
		VK_FORMAT_D24_UNORM_S8_UINT,
		VK_FORMAT_D32_SFLOAT_S8_UINT
	};

	de::MovePtr<tcu::TestCaseGroup>	depthTests	(new tcu::TestCaseGroup(testCtx, "depth_lrz", "Depth tests"));

	vk::VkImageCreateInfo imgInfoTmpl = {
		VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,										// VkStructureType			sType;
		DE_NULL,																	// const void*				pNext;
		0u,																			// VkImageCreateFlags		flags;
		VK_IMAGE_TYPE_2D,															// VkImageType				imageType;
		VK_FORMAT_D16_UNORM,																// VkFormat					format;
		{ 0u, 0u, 1u },									// VkExtent3D				extent;
		1u,																			// deUint32					mipLevels;
		1u,																			// deUint32					arrayLayers;
		VK_SAMPLE_COUNT_1_BIT,														// VkSampleCountFlagBits	samples;
		VK_IMAGE_TILING_OPTIMAL,													// VkImageTiling			tiling;
		VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,		// VkImageUsageFlags		usage;
		VK_SHARING_MODE_EXCLUSIVE,													// VkSharingMode			sharingMode;
		0u,																			// deUint32					queueFamilyIndexCount;
		DE_NULL,															// const deUint32*			pQueueFamilyIndices;
		VK_IMAGE_LAYOUT_UNDEFINED,													// VkImageLayout			initialLayout;
	};

	for (size_t formatNdx = 0; formatNdx < DE_LENGTH_OF_ARRAY(depthFormats); formatNdx++)
	{
		de::MovePtr<tcu::TestCaseGroup> formatTests (new tcu::TestCaseGroup(testCtx, getFormatCaseName(depthFormats[formatNdx]).c_str(), ""));

		de::MovePtr<tcu::TestCaseGroup> predefinedTests (new tcu::TestCaseGroup(testCtx, "predefined_tests", ""));
		{
			auto img1 = imgInfoTmpl;
			img1.format = depthFormats[formatNdx];
			auto img2 = img1;

			std::vector<vk::VkImageCreateInfo> images = {img1, img2};

			std::vector<RenderpassAttachment> rp1Attachemnts = {
				RenderpassAttachment{
					0,
					vk::VK_ATTACHMENT_LOAD_OP_LOAD,
					vk::VK_ATTACHMENT_STORE_OP_STORE,
					0.f, // depthClearVal
					0,   // baseArrayLayer
					1    // layerCount
				},
			};

			std::vector<SubpassDepth> rp1Subpass = {
				SubpassDepth {
					vk::VK_SUBPASS_CONTENTS_INLINE,
					0,
					std::vector<std::shared_ptr<DrawCallDepth>>({
						std::make_shared<DrawCallDepth>(VK_COMPARE_OP_GREATER_OR_EQUAL, true, 0.2f),
						std::make_shared<DrawCallDepth>(VK_COMPARE_OP_EQUAL, true, 0.3f),
						std::make_shared<DrawCallDepth>(VK_COMPARE_OP_GREATER_OR_EQUAL, true, 0.29f),
						std::make_shared<DrawCallDepth>(VK_COMPARE_OP_LESS, false, 0.4f),
					})
				}
			};

			std::vector<std::shared_ptr<DepthOp>> ops({
				std::make_shared<ClearDepthImg>(0, 0, 0.f),
				std::make_shared<RenderpassDepth>(rp1Attachemnts, rp1Subpass),
				std::make_shared<CopyDepthImg>(0, 1, 0, 0, 1),
			});

			predefinedTests->addChild(new DepthTest(testCtx,
				"clear_op_load_copy",
				"",
				images, ops));
		}

		{
			auto img1 = imgInfoTmpl;

			std::vector<vk::VkImageCreateInfo> images = {img1};

			std::vector<RenderpassAttachment> rp1Attachemnts = {
				RenderpassAttachment{
					0,
					vk::VK_ATTACHMENT_LOAD_OP_CLEAR,
					vk::VK_ATTACHMENT_STORE_OP_STORE,
					0.f, // depthClearVal
					0,   // baseArrayLayer
					1    // layerCount
				},
			};

			std::vector<SubpassDepth> rp1Subpass = {
				SubpassDepth {
					vk::VK_SUBPASS_CONTENTS_INLINE,
					0,
					std::vector<std::shared_ptr<DrawCallDepth>>({
						std::make_shared<DrawCallDepth>(VK_COMPARE_OP_GREATER_OR_EQUAL, true, 0.2f),
						std::make_shared<DrawCallDepth>(VK_COMPARE_OP_EQUAL, true, 0.3f),
						std::make_shared<DrawCallDepth>(VK_COMPARE_OP_GREATER_OR_EQUAL, true, 0.29f),
						std::make_shared<DrawCallDepth>(VK_COMPARE_OP_LESS, false, 0.4f),
					})
				}
			};


			std::vector<RenderpassAttachment> rp2Attachemnts = {
				RenderpassAttachment{
					0,
					vk::VK_ATTACHMENT_LOAD_OP_LOAD,
					vk::VK_ATTACHMENT_STORE_OP_STORE,
					0.f, // depthClearVal
					0,   // baseArrayLayer
					1    // layerCount
				},
			};

			std::vector<SubpassDepth> rp2Subpass = {
				SubpassDepth {
					vk::VK_SUBPASS_CONTENTS_INLINE,
					0,
					std::vector<std::shared_ptr<DrawCallDepth>>({
						std::make_shared<DrawCallDepth>(VK_COMPARE_OP_GREATER_OR_EQUAL, true, 0.28f),
					})
				}
			};

			std::vector<std::shared_ptr<DepthOp>> ops({
				std::make_shared<RenderpassDepth>(rp1Attachemnts, rp1Subpass),
				std::make_shared<RenderpassDepth>(rp2Attachemnts, rp2Subpass),
			});

			predefinedTests->addChild(new DepthTest(testCtx,
				"op_clear_op_load",
				"",
				images, ops));
		}

		{
			auto img1 = imgInfoTmpl;
			img1.arrayLayers = 2;

			std::vector<vk::VkImageCreateInfo> images = {img1};

			std::vector<RenderpassAttachment> rp1Attachemnts = {
				RenderpassAttachment{
					0,
					vk::VK_ATTACHMENT_LOAD_OP_CLEAR,
					vk::VK_ATTACHMENT_STORE_OP_STORE,
					0.f, // depthClearVal
					0,   // baseArrayLayer
					1    // layerCount
				},
			};

			std::vector<SubpassDepth> rp1Subpass = {
				SubpassDepth {
					vk::VK_SUBPASS_CONTENTS_INLINE,
					0,
					std::vector<std::shared_ptr<DrawCallDepth>>({
						std::make_shared<DrawCallDepth>(VK_COMPARE_OP_GREATER_OR_EQUAL, true, 0.2f),
						std::make_shared<DrawCallDepth>(VK_COMPARE_OP_EQUAL, true, 0.3f),
						std::make_shared<DrawCallDepth>(VK_COMPARE_OP_GREATER_OR_EQUAL, true, 0.29f),
						std::make_shared<DrawCallDepth>(VK_COMPARE_OP_LESS, false, 0.4f),
					})
				}
			};


			std::vector<RenderpassAttachment> rp2Attachemnts = {
				RenderpassAttachment{
					0,
					vk::VK_ATTACHMENT_LOAD_OP_LOAD,
					vk::VK_ATTACHMENT_STORE_OP_STORE,
					0.f, // depthClearVal
					1,   // baseArrayLayer
					1    // layerCount
				},
			};

			std::vector<SubpassDepth> rp2Subpass = {
				SubpassDepth {
					vk::VK_SUBPASS_CONTENTS_INLINE,
					0,
					std::vector<std::shared_ptr<DrawCallDepth>>({
						std::make_shared<DrawCallDepth>(VK_COMPARE_OP_LESS, true, 0.9f),
					})
				}
			};

			std::vector<std::shared_ptr<DepthOp>> ops({
				std::make_shared<ClearDepthImg>(0, 1, 1.f),
				std::make_shared<RenderpassDepth>(rp1Attachemnts, rp1Subpass),
				std::make_shared<RenderpassDepth>(rp2Attachemnts, rp2Subpass),
			});

			predefinedTests->addChild(new DepthTest(testCtx,
				"clear_layer_1_op_load_0_op_load_1",
				"",
				images, ops));
		}

		formatTests->addChild(predefinedTests.release());

		struct DepthRange
		{
			float min;
			float max;
			std::string name;
		};

		auto ranges = {
			DepthRange {
				0.f, 1.f, "depth_range_0_1"
			},
			DepthRange {
				0.5f, 0.5f + (1.f / 2048.f), "depth_range_0_5_0_5_plus_epsilon"
			},
		};

		for (auto& range : ranges)
		{
			de::MovePtr<tcu::TestCaseGroup> rangeTests (new tcu::TestCaseGroup(testCtx, range.name.c_str(), ""));

			const auto clearValues = {range.min, range.max, (range.min + range.max) / 2.f};
			std::vector<float> depthForDraws;
			for (float d = range.min; d <= range.max; d += (range.max - range.min) / 4.f)
			{
				depthForDraws.push_back(d);
			}

			de::Random random(123);
			for (int testIdx = 0; testIdx < 5000; testIdx++)
			{
				std::vector<std::shared_ptr<DepthOp>> ops;

				std::vector<vk::VkImageCreateInfo> images;
				int imageCount = random.getInt(1, 3);
				for (int i = 0; i < imageCount; i++)
				{
					auto img1 = imgInfoTmpl;
					img1.format = depthFormats[formatNdx];

					img1.arrayLayers = random.getInt(1, 2);
					images.push_back(img1);

					for (int layerIdx = 0; layerIdx < img1.arrayLayers; layerIdx++) {
						ops.push_back(std::make_shared<ClearDepthImg>(i, layerIdx, random.choose<float>(clearValues.begin(), clearValues.end())));
					}
				}

				int rpCount = random.getInt(2, 4);

				for (int rpIdx = 0; rpIdx < rpCount; rpIdx++)
				{
					int rpAttImg = random.getInt(1, imageCount) - 1;
					auto& imgInfo = images[rpAttImg];
					int layer = random.getInt(0, imgInfo.arrayLayers - 1);

					auto loadOp = (vk::VkAttachmentLoadOp) random.getInt(0, 1);
					auto depthClearVal = random.choose<float>(clearValues.begin(), clearValues.end());

					std::vector<RenderpassAttachment> rpAttachemnts = {

						RenderpassAttachment{
							(uint32_t)rpAttImg,
							loadOp,
							vk::VK_ATTACHMENT_STORE_OP_STORE,
							depthClearVal, // depthClearVal
							(unsigned)layer,   // baseArrayLayer
							1    // layerCount
						},
					};

					std::vector<std::shared_ptr<DrawCallDepth>> drawCalls;
					int drawCallCount = random.getInt(0, 3);

					static const std::vector<VkCompareOp> lessDirections = {VK_COMPARE_OP_LESS, VK_COMPARE_OP_LESS_OR_EQUAL, VK_COMPARE_OP_EQUAL, VK_COMPARE_OP_NEVER};
					static const std::vector<VkCompareOp> greaterDirections = {VK_COMPARE_OP_GREATER, VK_COMPARE_OP_GREATER_OR_EQUAL, VK_COMPARE_OP_EQUAL, VK_COMPARE_OP_NEVER};
					static const std::vector<VkCompareOp> randomDirections = {VK_COMPARE_OP_ALWAYS, VK_COMPARE_OP_NOT_EQUAL, VK_COMPARE_OP_LESS, VK_COMPARE_OP_LESS_OR_EQUAL, VK_COMPARE_OP_GREATER, VK_COMPARE_OP_GREATER_OR_EQUAL, VK_COMPARE_OP_EQUAL, VK_COMPARE_OP_NEVER};
					static const std::vector<std::vector<VkCompareOp>> directions = {lessDirections, greaterDirections, randomDirections};

					auto directionsPool = random.choose<std::vector<VkCompareOp>>(directions.begin(), directions.end());

					for (int drawIdx = 0; drawIdx < drawCallCount; drawIdx++)
					{
						auto compareOp = random.choose<VkCompareOp>(directionsPool.begin(), directionsPool.end());
						auto depth = random.choose<float>(depthForDraws.begin(), depthForDraws.end());
						bool glFragDepth = random.getBool();
						drawCalls.push_back(std::make_shared<DrawCallDepth>(
							compareOp,
							true,
							depth,
							glFragDepth)
						);
					}

					std::vector<SubpassDepth> rpSubpass = {
						SubpassDepth {
							(testIdx % 2 == 0) ? vk::VK_SUBPASS_CONTENTS_INLINE : vk::VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS,
							0,
							drawCalls
						}
					};

					std::shared_ptr<DepthOp> opBeforeRp;
					int rnd = random.getInt(1, 10);
					if (rnd < 6) {
						// Do nothing
					} else if (rnd < 8) {
						auto clearDepth = random.choose<float>(clearValues.begin(), clearValues.end());
						opBeforeRp = std::make_shared<ClearDepthImg>(rpAttImg, layer, clearDepth);
					} else if (rnd < 9) {
						int rpAttImg = random.getInt(1, imageCount) - 1;
						int layer = random.getInt(0, images[rpAttImg].arrayLayers - 1);
						auto clearDepth = random.choose<float>(clearValues.begin(), clearValues.end());
						opBeforeRp =
							std::make_shared<ClearDepthImg>(
								rpAttImg,
								layer,
								clearDepth);
					} else if (imageCount > 1) {
						int attSrc = 0;
						int attDst = 0;
						while (attSrc == attDst) {
							attSrc = random.getInt(0, imageCount - 1);
							attDst = random.getInt(0, imageCount - 1);
						}

						int layerSrc = random.getInt(0, images[attSrc].arrayLayers - 1);
						int layerDst = random.getInt(0, images[attDst].arrayLayers - 1);

						opBeforeRp =
							std::make_shared<CopyDepthImg>(
								attSrc, attDst,
								layerSrc, layerDst,
								1);
					}

					if (opBeforeRp) {
						ops.push_back(opBeforeRp);
					}

					ops.push_back(std::make_shared<RenderpassDepth>(rpAttachemnts, rpSubpass));
				}

				std::ostringstream name;
				name << "rand_" << testIdx;
				rangeTests->addChild(new DepthTest(testCtx,
					name.str(),
					"",
					images, ops));

			}
			formatTests->addChild(rangeTests.release());
		}

		depthTests->addChild(formatTests.release());
	}

	return depthTests.release();
}

} // pipeline
} // vkt
