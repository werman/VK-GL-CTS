/*------------------------------------------------------------------------
 * Vulkan Conformance Tests
 * ------------------------
 *
 * Copyright (c) 2026 Valve Corporation.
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
 * \brief Mesh shader tests for state interactions and output layouts
 *
 * The cases cover areas that a mesh shader implementation can get wrong
 * when it runs mesh workgroups on compute hardware or emulates a primitive
 * type with another one:
 *
 * - compute_after_*: a compute dispatch after a mesh draw, without a new
 *   compute pipeline bind, must run the bound compute pipeline.
 * - cull_primitive_*: per-primitive culling with many workgroups and
 *   different primitive counts must not affect other workgroups.
 * - vertex_outputs_*: wide per-vertex user outputs
 *   together with built-in outputs.
 * - points_*: point primitives must not be affected by cull mode, must not
 *   produce fragments outside the viewport and must take flat values from
 *   their only vertex.
 * - lines_bresenham_msaa: Bresenham lines with multisampling must match the
 *   same lines drawn with a vertex shader, also after a triangle draw.
 * - multiview_viewport_*: per-primitive viewport index that depends on the
 *   view index, with and without a primitive shading rate output.
 * - *_primid_per_primitive: fragment gl_PrimitiveID together with a
 *   per-primitive input, also in a separately compiled fragment library.
 *//*--------------------------------------------------------------------*/

#include "vktMeshShaderRegressionTestsEXT.hpp"
#include "vktMeshShaderUtil.hpp"
#include "vktTestCaseUtil.hpp"
#include "vkImageWithMemory.hpp"
#include "vkBufferWithMemory.hpp"
#include "vkBarrierUtil.hpp"
#include "vkBuilderUtil.hpp"
#include "vkObjUtil.hpp"
#include "vkTypeUtil.hpp"
#include "vkCmdUtil.hpp"
#include "vkImageUtil.hpp"
#include "tcuImageCompare.hpp"
#include "tcuTexture.hpp"
#include "tcuTextureUtil.hpp"
#include "tcuVectorUtil.hpp"

#include <cstring>
#include <sstream>
#include <utility>
#include <vector>

namespace vkt
{
namespace MeshShader
{
namespace
{
using namespace vk;

constexpr VkFormat kColorFormat = VK_FORMAT_R8G8B8A8_UNORM;
constexpr VkFormat kDepthFormat = VK_FORMAT_D16_UNORM;

void requireDynamicRendering(Context &context)
{
    context.requireDeviceFunctionality("VK_KHR_dynamic_rendering");
    if (!context.getDynamicRenderingFeatures().dynamicRendering)
        TCU_THROW(NotSupportedError, "dynamicRendering not supported");
}

void requireFragmentStores(Context &context)
{
    if (!context.getDeviceFeatures().fragmentStoresAndAtomics)
        TCU_THROW(NotSupportedError, "fragmentStoresAndAtomics not supported");
}

/* Color target with optional resolve and depth attachments. The color result
 * (resolved if multisampled) is copied to a host-visible buffer at the end.
 */
struct TargetDesc
{
    uint32_t width;
    uint32_t height;
    uint32_t layers               = 1u;
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
    bool depth                    = false;
    uint32_t viewMask             = 0u;
};

VkImageCreateInfo makeTargetImageInfo(const TargetDesc &desc, VkFormat format, VkSampleCountFlagBits samples,
                                      VkImageUsageFlags usage)
{
    VkImageCreateInfo info = initVulkanStructure();
    info.imageType         = VK_IMAGE_TYPE_2D;
    info.format            = format;
    info.extent            = makeExtent3D(desc.width, desc.height, 1u);
    info.mipLevels         = 1u;
    info.arrayLayers       = desc.layers;
    info.samples           = samples;
    info.tiling            = VK_IMAGE_TILING_OPTIMAL;
    info.usage             = usage;
    info.sharingMode       = VK_SHARING_MODE_EXCLUSIVE;
    info.initialLayout     = VK_IMAGE_LAYOUT_UNDEFINED;
    return info;
}

class Target
{
public:
    Target(Context &context, const TargetDesc &desc)
        : m_desc(desc)
        , m_ctx(context.getContextCommonData())
        , m_colorFormat(kColorFormat)
    {
        const bool msaa       = desc.samples != VK_SAMPLE_COUNT_1_BIT;
        const auto viewType   = desc.layers > 1u ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
        const auto colorRange = makeImageSubresourceRange(VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, desc.layers);

        m_color     = de::MovePtr<ImageWithMemory>(new ImageWithMemory(
            m_ctx.vkd, m_ctx.device, m_ctx.allocator,
            makeTargetImageInfo(desc, kColorFormat, desc.samples,
                                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                    (msaa ? 0u : (VkImageUsageFlags)VK_IMAGE_USAGE_TRANSFER_SRC_BIT)),
            MemoryRequirement::Any));
        m_colorView = makeImageView(m_ctx.vkd, m_ctx.device, m_color->get(), viewType, kColorFormat, colorRange);

        if (msaa)
        {
            m_resolve = de::MovePtr<ImageWithMemory>(new ImageWithMemory(
                m_ctx.vkd, m_ctx.device, m_ctx.allocator,
                makeTargetImageInfo(desc, kColorFormat, VK_SAMPLE_COUNT_1_BIT,
                                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT),
                MemoryRequirement::Any));
            m_resolveView =
                makeImageView(m_ctx.vkd, m_ctx.device, m_resolve->get(), viewType, kColorFormat, colorRange);
        }

        if (desc.depth)
        {
            m_depth     = de::MovePtr<ImageWithMemory>(new ImageWithMemory(
                m_ctx.vkd, m_ctx.device, m_ctx.allocator,
                makeTargetImageInfo(desc, kDepthFormat, desc.samples, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT),
                MemoryRequirement::Any));
            m_depthView = makeImageView(m_ctx.vkd, m_ctx.device, m_depth->get(), viewType, kDepthFormat,
                                        makeImageSubresourceRange(VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u, 0u, desc.layers));
        }

        const VkDeviceSize size =
            VkDeviceSize(desc.width) * desc.height * desc.layers * tcu::getPixelSize(mapVkFormat(kColorFormat));
        m_buffer = de::MovePtr<BufferWithMemory>(new BufferWithMemory(
            m_ctx.vkd, m_ctx.device, m_ctx.allocator, makeBufferCreateInfo(size, VK_BUFFER_USAGE_TRANSFER_DST_BIT),
            MemoryRequirement::HostVisible));

        m_renderingInfo                         = initVulkanStructure();
        m_renderingInfo.viewMask                = desc.viewMask;
        m_renderingInfo.colorAttachmentCount    = 1u;
        m_renderingInfo.pColorAttachmentFormats = &m_colorFormat;
        m_renderingInfo.depthAttachmentFormat   = desc.depth ? kDepthFormat : VK_FORMAT_UNDEFINED;
    }

    const VkPipelineRenderingCreateInfo *renderingCreateInfo() const
    {
        return &m_renderingInfo;
    }

    void begin(VkCommandBuffer cmd, const tcu::Vec4 &clearColor, float clearDepth = 1.0f) const
    {
        const auto colorRange = makeImageSubresourceRange(VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, m_desc.layers);
        std::vector<VkImageMemoryBarrier> barriers;
        barriers.push_back(makeImageMemoryBarrier(0u, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                                                  VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, m_color->get(),
                                                  colorRange));
        if (m_resolve)
            barriers.push_back(
                makeImageMemoryBarrier(0u, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, m_resolve->get(), colorRange));
        if (m_depth)
            barriers.push_back(makeImageMemoryBarrier(
                0u, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, m_depth->get(),
                makeImageSubresourceRange(VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u, 0u, m_desc.layers)));
        m_ctx.vkd.cmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                     VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                         VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                         VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                                     0u, 0u, nullptr, 0u, nullptr, uint32_t(barriers.size()), barriers.data());

        VkRenderingAttachmentInfo color = initVulkanStructure();
        color.imageView                 = *m_colorView;
        color.imageLayout               = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        color.resolveMode               = m_resolve ? VK_RESOLVE_MODE_AVERAGE_BIT : VK_RESOLVE_MODE_NONE;
        color.resolveImageView          = m_resolve ? *m_resolveView : VK_NULL_HANDLE;
        color.resolveImageLayout        = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        color.loadOp                    = VK_ATTACHMENT_LOAD_OP_CLEAR;
        color.storeOp                   = VK_ATTACHMENT_STORE_OP_STORE;
        color.clearValue                = makeClearValueColor(clearColor);

        VkRenderingAttachmentInfo depth = initVulkanStructure();
        depth.imageView                 = m_depth ? *m_depthView : VK_NULL_HANDLE;
        depth.imageLayout               = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        depth.loadOp                    = VK_ATTACHMENT_LOAD_OP_CLEAR;
        depth.storeOp                   = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        depth.clearValue                = makeClearValueDepthStencil(clearDepth, 0u);

        VkRenderingInfo info      = initVulkanStructure();
        info.renderArea           = makeRect2D(m_desc.width, m_desc.height);
        info.layerCount           = m_desc.viewMask ? 1u : m_desc.layers;
        info.viewMask             = m_desc.viewMask;
        info.colorAttachmentCount = 1u;
        info.pColorAttachments    = &color;
        info.pDepthAttachment     = m_depth ? &depth : nullptr;
        m_ctx.vkd.cmdBeginRendering(cmd, &info);
    }

    void end(VkCommandBuffer cmd) const
    {
        m_ctx.vkd.cmdEndRendering(cmd);
        copyImageToBuffer(m_ctx.vkd, cmd, m_resolve ? m_resolve->get() : m_color->get(), m_buffer->get(),
                          tcu::IVec2(int(m_desc.width), int(m_desc.height)), VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                          VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, m_desc.layers);
    }

    tcu::ConstPixelBufferAccess result() const
    {
        invalidateAlloc(m_ctx.vkd, m_ctx.device, m_buffer->getAllocation());
        return tcu::ConstPixelBufferAccess(mapVkFormat(kColorFormat), int(m_desc.width), int(m_desc.height),
                                           int(m_desc.layers), m_buffer->getAllocation().getHostPtr());
    }

private:
    const TargetDesc m_desc;
    const ContextCommonData m_ctx;
    const VkFormat m_colorFormat;
    de::MovePtr<ImageWithMemory> m_color;
    de::MovePtr<ImageWithMemory> m_resolve;
    de::MovePtr<ImageWithMemory> m_depth;
    Move<VkImageView> m_colorView;
    Move<VkImageView> m_resolveView;
    Move<VkImageView> m_depthView;
    de::MovePtr<BufferWithMemory> m_buffer;
    VkPipelineRenderingCreateInfo m_renderingInfo;
};

using StageList = std::vector<std::pair<VkShaderStageFlagBits, VkShaderModule>>;

Move<VkPipeline> makePipeline(const DeviceInterface &vkd, VkDevice device, VkPipelineLayout layout,
                              const StageList &stages, const Target &target, const std::vector<VkViewport> &viewports,
                              const std::vector<VkRect2D> &scissors,
                              const VkPipelineRasterizationStateCreateInfo *raster    = nullptr,
                              const VkPipelineMultisampleStateCreateInfo *multisample = nullptr,
                              const VkPipelineDepthStencilStateCreateInfo *depth      = nullptr,
                              VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
                              const VkPipelineFragmentShadingRateStateCreateInfoKHR *rate = nullptr)
{
    std::vector<VkPipelineShaderStageCreateInfo> infos;
    for (const auto &stage : stages)
    {
        VkPipelineShaderStageCreateInfo info = initVulkanStructure();
        info.stage                           = stage.first;
        info.module                          = stage.second;
        info.pName                           = "main";
        infos.push_back(info);
    }
    const VkPipelineVertexInputStateCreateInfo vertexInput = initVulkanStructure();
    VkPipelineInputAssemblyStateCreateInfo inputAssembly   = initVulkanStructure();
    inputAssembly.topology                                 = topology;
    auto rendering                                         = *target.renderingCreateInfo();
    if (rate)
        rendering.pNext = rate;
    return makeGraphicsPipeline(vkd, device, VK_NULL_HANDLE, layout, 0u, infos, VK_NULL_HANDLE, viewports, scissors, 0u,
                                raster, multisample, depth, nullptr, nullptr, &rendering, &vertexInput, &inputAssembly);
}

de::MovePtr<BufferWithMemory> makeHostBuffer(const ContextCommonData &ctx, VkDeviceSize size, VkBufferUsageFlags usage)
{
    return de::MovePtr<BufferWithMemory>(new BufferWithMemory(
        ctx.vkd, ctx.device, ctx.allocator, makeBufferCreateInfo(size, usage), MemoryRequirement::HostVisible));
}

void zeroBuffer(const ContextCommonData &ctx, BufferWithMemory &buffer, VkDeviceSize size)
{
    std::memset(buffer.getAllocation().getHostPtr(), 0, size_t(size));
    flushAlloc(ctx.vkd, ctx.device, buffer.getAllocation());
}

/* A single storage buffer binding visible to the given stages. */
struct StorageBinding
{
    Move<VkDescriptorSetLayout> layout;
    Move<VkDescriptorPool> pool;
    Move<VkDescriptorSet> set;

    StorageBinding(const ContextCommonData &ctx, VkShaderStageFlags stages, VkBuffer buffer)
    {
        layout          = DescriptorSetLayoutBuilder()
                              .addSingleBinding(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, stages)
                              .build(ctx.vkd, ctx.device);
        pool            = DescriptorPoolBuilder()
                              .addType(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                              .build(ctx.vkd, ctx.device, VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT, 1u);
        set             = makeDescriptorSet(ctx.vkd, ctx.device, *pool, *layout);
        const auto info = makeDescriptorBufferInfo(buffer, 0u, VK_WHOLE_SIZE);
        DescriptorSetUpdateBuilder()
            .writeSingle(*set, DescriptorSetUpdateBuilder::Location::binding(0u), VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                         &info)
            .update(ctx.vkd, ctx.device);
    }
};

void hostBarrier(const DeviceInterface &vkd, VkCommandBuffer cmd)
{
    const auto barrier = makeMemoryBarrier(VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT);
    cmdPipelineMemoryBarrier(vkd, cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_HOST_BIT, &barrier);
}

const char *kMeshHeader = "#version 460\n#extension GL_EXT_mesh_shader : require\n";

/* ------------------------------------------------------------------------
 * compute_after_*: compute dispatches around a mesh draw.
 *
 * The compute pipeline is bound once. Each dispatch writes its own range of a
 * storage buffer, selected with a push constant. The mesh pipeline has a
 * different workgroup size than the compute pipeline.
 * ------------------------------------------------------------------------ */

struct ComputeAfterParams
{
    bool task;
    bool dispatchBeforeDraw;
};

constexpr uint32_t kComputeLocalSize  = 64u;
constexpr uint32_t kComputeDispatches = 3u;

void checkComputeAfter(Context &context, ComputeAfterParams p)
{
    checkTaskMeshShaderSupportEXT(context, p.task, true);
    requireDynamicRendering(context);
}

void initComputeAfter(SourceCollections &dst, ComputeAfterParams p)
{
    const auto options = getMinMeshEXTBuildOptions(dst.usedVulkanVersion);

    dst.glslSources.add("comp") << glu::ComputeSource(
        "#version 460\n"
        "layout(local_size_x=" +
        std::to_string(kComputeLocalSize) +
        ") in;\n"
        "layout(set=0,binding=0,std430) buffer B { uint v[]; } b;\n"
        "layout(push_constant) uniform PC { uint base; } pc;\n"
        "void main(){ uint i=pc.base+gl_GlobalInvocationID.x; b.v[i]=0xC0DE0000u+i; }\n");

    if (p.task)
        dst.glslSources.add("task") << glu::TaskSource(std::string(kMeshHeader) +
                                                       "layout(local_size_x=32) in;\n"
                                                       "void main(){ EmitMeshTasksEXT(1u,1u,1u); }\n")
                                    << options;

    std::ostringstream mesh;
    mesh << kMeshHeader << "layout(local_size_x=128) in;\n"
         << "layout(triangles,max_vertices=3,max_primitives=1) out;\n"
         << "shared uint s[128];\n"
         << "void main(){\n"
         << "  s[gl_LocalInvocationIndex]=gl_LocalInvocationIndex;\n"
         << "  barrier();\n"
         << "  SetMeshOutputsEXT(3u,1u);\n"
         << "  uint i=gl_LocalInvocationIndex;\n"
         << "  if(i<3u){\n"
         << "    vec2 c=i==0u?vec2(-1.0,-1.0):i==1u?vec2(3.0,-1.0):vec2(-1.0,3.0);\n"
         << "    float bad=s[127u-i]==127u-i?0.0:8.0;\n"
         << "    gl_MeshVerticesEXT[i].gl_Position=vec4(c.x+bad,c.y,0.0,1.0);\n"
         << "  }\n"
         << "  if(i==0u) gl_PrimitiveTriangleIndicesEXT[0]=uvec3(0u,1u,2u);\n"
         << "}\n";
    dst.glslSources.add("mesh") << glu::MeshSource(mesh.str()) << options;

    dst.glslSources.add("frag") << glu::FragmentSource(
        "#version 460\nlayout(location=0) out vec4 o;\nvoid main(){ o=vec4(1.0); }\n");
}

tcu::TestStatus runComputeAfter(Context &context, ComputeAfterParams p)
{
    const auto ctx             = context.getContextCommonData();
    const auto &binaries       = context.getBinaryCollection();
    const uint32_t valueCount  = kComputeLocalSize * kComputeDispatches;
    const VkDeviceSize bufSize = valueCount * sizeof(uint32_t);
    const auto buffer          = makeHostBuffer(ctx, bufSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    zeroBuffer(ctx, *buffer, bufSize);

    StorageBinding binding(ctx, VK_SHADER_STAGE_COMPUTE_BIT, buffer->get());
    const auto pcRange       = makePushConstantRange(VK_SHADER_STAGE_COMPUTE_BIT, 0u, 4u);
    const auto computeLayout = makePipelineLayout(ctx.vkd, ctx.device, *binding.layout, &pcRange);
    const auto comp          = createShaderModule(ctx.vkd, ctx.device, binaries.get("comp"));
    const auto computePipe   = makeComputePipeline(ctx.vkd, ctx.device, *computeLayout, *comp);

    const TargetDesc desc{16u, 16u};
    Target target(context, desc);
    const auto meshLayout = makePipelineLayout(ctx.vkd, ctx.device);
    const auto mesh       = createShaderModule(ctx.vkd, ctx.device, binaries.get("mesh"));
    const auto frag       = createShaderModule(ctx.vkd, ctx.device, binaries.get("frag"));
    Move<VkShaderModule> task;
    StageList stages;
    if (p.task)
    {
        task = createShaderModule(ctx.vkd, ctx.device, binaries.get("task"));
        stages.emplace_back(VK_SHADER_STAGE_TASK_BIT_EXT, *task);
    }
    stages.emplace_back(VK_SHADER_STAGE_MESH_BIT_EXT, *mesh);
    stages.emplace_back(VK_SHADER_STAGE_FRAGMENT_BIT, *frag);
    const std::vector<VkViewport> viewports(1u, makeViewport(desc.width, desc.height));
    const std::vector<VkRect2D> scissors(1u, makeRect2D(desc.width, desc.height));
    const auto meshPipe = makePipeline(ctx.vkd, ctx.device, *meshLayout, stages, target, viewports, scissors);

    CommandPoolWithBuffer cmd(ctx.vkd, ctx.device, ctx.qfIndex);
    const auto cb = *cmd.cmdBuffer;
    beginCommandBuffer(ctx.vkd, cb);
    ctx.vkd.cmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, *computePipe);
    ctx.vkd.cmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, *computeLayout, 0u, 1u, &binding.set.get(), 0u,
                                  nullptr);
    uint32_t dispatch     = 0u;
    const auto doDispatch = [&]()
    {
        const uint32_t base = dispatch * kComputeLocalSize;
        ctx.vkd.cmdPushConstants(cb, *computeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, 4u, &base);
        ctx.vkd.cmdDispatch(cb, 1u, 1u, 1u);
        dispatch++;
    };
    if (p.dispatchBeforeDraw)
        doDispatch();
    target.begin(cb, tcu::Vec4(0.0f));
    ctx.vkd.cmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, *meshPipe);
    ctx.vkd.cmdDrawMeshTasksEXT(cb, 1u, 1u, 1u);
    target.end(cb);
    while (dispatch < kComputeDispatches)
        doDispatch();
    hostBarrier(ctx.vkd, cb);
    endCommandBuffer(ctx.vkd, cb);
    submitCommandsAndWait(ctx.vkd, ctx.device, ctx.queue, cb);

    invalidateAlloc(ctx.vkd, ctx.device, buffer->getAllocation());
    const auto values = reinterpret_cast<const uint32_t *>(buffer->getAllocation().getHostPtr());
    auto &log         = context.getTestContext().getLog();
    uint32_t wrong    = 0u;
    for (uint32_t i = 0u; i < valueCount; i++)
        if (values[i] != 0xC0DE0000u + i)
        {
            if (wrong < 8u)
                log << tcu::TestLog::Message << "value " << i << ": got 0x" << std::hex << values[i] << ", expected 0x"
                    << 0xC0DE0000u + i << std::dec << tcu::TestLog::EndMessage;
            wrong++;
        }
    const auto image = target.result();
    if (image.getPixel(8, 8) != tcu::Vec4(1.0f))
        return tcu::TestStatus::fail("Mesh draw did not render");
    if (wrong)
        return tcu::TestStatus::fail(std::to_string(wrong) + " compute results wrong after the mesh draw");
    return tcu::TestStatus::pass("Pass");
}

/* ------------------------------------------------------------------------
 * cull_primitive_*: per-primitive culling across many workgroups.
 *
 * Each workgroup draws one row of short horizontal lines and culls the odd
 * ones. Every fourth workgroup waits before it sets its output counts, so
 * that it initializes its own state after its neighbours have culled their
 * primitives. The fragment shader records each primitive it sees.
 * ------------------------------------------------------------------------ */

constexpr uint32_t kCullGroups = 256u;

uint32_t cullWidth(uint32_t primitives)
{
    return primitives * 2u;
}

void checkCull(Context &context, uint32_t primitives)
{
    checkTaskMeshShaderSupportEXT(context, false, true);
    requireDynamicRendering(context);
    requireFragmentStores(context);
    const auto &props = context.getMeshShaderPropertiesEXT();
    if (props.maxMeshOutputPrimitives < primitives || props.maxMeshOutputVertices < primitives + 1u ||
        props.maxMeshWorkGroupCount[0] < kCullGroups)
        TCU_THROW(NotSupportedError, "Mesh output limits too small");
}

void initCull(SourceCollections &dst, uint32_t primitives)
{
    const auto options = getMinMeshEXTBuildOptions(dst.usedVulkanVersion);
    const auto P       = std::to_string(primitives);
    std::ostringstream mesh;
    mesh << kMeshHeader << "layout(local_size_x=32) in;\n"
         << "layout(lines,max_vertices=" << primitives + 1u << ",max_primitives=" << P << ") out;\n"
         << "layout(push_constant) uniform PC { uint spin; uint magic; } pc;\n"
         << "layout(location=0) perprimitiveEXT flat out uint pid[];\n"
         << "void main(){\n"
         << "  uint g=gl_WorkGroupID.x;\n"
         << "  uint acc=g;\n"
         << "  if((g&3u)==0u){ for(uint i=0u;i<pc.spin;i++) acc=acc*1664525u+1013904223u; }\n"
         << "  SetMeshOutputsEXT(" << primitives + 1u << "u," << P << "u);\n"
         << "  float off=acc==pc.magic?0.5:0.0;\n"
         << "  for(uint v=gl_LocalInvocationIndex;v<=" << P << "u;v+=32u)\n"
         << "    gl_MeshVerticesEXT[v].gl_Position=vec4((float(v)*2.0+off)/" << cullWidth(primitives)
         << ".0*2.0-1.0,(float(g)+0.5)/" << kCullGroups << ".0*2.0-1.0,0.0,1.0);\n"
         << "  for(uint p=gl_LocalInvocationIndex;p<" << P << "u;p+=32u){\n"
         << "    gl_PrimitiveLineIndicesEXT[p]=uvec2(p,p+1u);\n"
         << "    pid[p]=g*" << P << "u+p;\n"
         << "    gl_MeshPrimitivesEXT[p].gl_CullPrimitiveEXT=(p&1u)!=0u;\n"
         << "  }\n"
         << "}\n";
    dst.glslSources.add("mesh") << glu::MeshSource(mesh.str()) << options;

    std::ostringstream frag;
    frag << kMeshHeader << "layout(location=0) perprimitiveEXT flat in uint pid;\n"
         << "layout(set=0,binding=0,std430) buffer B { uint stray; uint seen[]; } b;\n"
         << "layout(location=0) out vec4 o;\n"
         << "void main(){\n"
         << "  if(pid<" << primitives * kCullGroups << "u) atomicOr(b.seen[pid],1u); else atomicAdd(b.stray,1u);\n"
         << "  o=vec4(1.0);\n"
         << "}\n";
    dst.glslSources.add("frag") << glu::FragmentSource(frag.str()) << options;
}

tcu::TestStatus runCull(Context &context, uint32_t primitives)
{
    const auto ctx             = context.getContextCommonData();
    const auto &binaries       = context.getBinaryCollection();
    const uint32_t total       = primitives * kCullGroups;
    const VkDeviceSize bufSize = (total + 1u) * sizeof(uint32_t);
    const auto buffer          = makeHostBuffer(ctx, bufSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    zeroBuffer(ctx, *buffer, bufSize);

    const TargetDesc desc{cullWidth(primitives), kCullGroups};
    Target target(context, desc);
    StorageBinding binding(ctx, VK_SHADER_STAGE_FRAGMENT_BIT, buffer->get());
    const auto pcRange = makePushConstantRange(VK_SHADER_STAGE_MESH_BIT_EXT, 0u, 8u);
    const auto layout  = makePipelineLayout(ctx.vkd, ctx.device, *binding.layout, &pcRange);
    const auto mesh    = createShaderModule(ctx.vkd, ctx.device, binaries.get("mesh"));
    const auto frag    = createShaderModule(ctx.vkd, ctx.device, binaries.get("frag"));
    const std::vector<VkViewport> viewports(1u, makeViewport(desc.width, desc.height));
    const std::vector<VkRect2D> scissors(1u, makeRect2D(desc.width, desc.height));
    const auto pipeline = makePipeline(ctx.vkd, ctx.device, *layout,
                                       {{VK_SHADER_STAGE_MESH_BIT_EXT, *mesh}, {VK_SHADER_STAGE_FRAGMENT_BIT, *frag}},
                                       target, viewports, scissors);

    CommandPoolWithBuffer cmd(ctx.vkd, ctx.device, ctx.qfIndex);
    const auto cb = *cmd.cmdBuffer;
    beginCommandBuffer(ctx.vkd, cb);
    target.begin(cb, tcu::Vec4(0.0f));
    ctx.vkd.cmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, *pipeline);
    ctx.vkd.cmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, *layout, 0u, 1u, &binding.set.get(), 0u,
                                  nullptr);
    const uint32_t constants[2] = {20000u, 0xFFFFFFFFu};
    ctx.vkd.cmdPushConstants(cb, *layout, VK_SHADER_STAGE_MESH_BIT_EXT, 0u, sizeof(constants), constants);
    ctx.vkd.cmdDrawMeshTasksEXT(cb, kCullGroups, 1u, 1u);
    target.end(cb);
    hostBarrier(ctx.vkd, cb);
    endCommandBuffer(ctx.vkd, cb);
    submitCommandsAndWait(ctx.vkd, ctx.device, ctx.queue, cb);

    invalidateAlloc(ctx.vkd, ctx.device, buffer->getAllocation());
    const auto values      = reinterpret_cast<const uint32_t *>(buffer->getAllocation().getHostPtr());
    auto &log              = context.getTestContext().getLog();
    uint32_t culledVisible = 0u, missing = 0u;
    for (uint32_t i = 0u; i < total; i++)
    {
        const bool expected = (i % primitives) % 2u == 0u;
        const bool seen     = values[1u + i] != 0u;
        if (seen == expected)
            continue;
        if (culledVisible + missing < 16u)
            log << tcu::TestLog::Message << "workgroup " << i / primitives << " primitive " << i % primitives
                << (seen ? ": culled but rasterized" : ": not culled but missing") << tcu::TestLog::EndMessage;
        (seen ? culledVisible : missing)++;
    }
    log << tcu::TestLog::Message << "culled but rasterized: " << culledVisible << ", missing: " << missing
        << ", stray fragments: " << values[0] << tcu::TestLog::EndMessage;
    if (culledVisible || missing || values[0])
        return tcu::TestStatus::fail("Wrong set of rasterized primitives");
    return tcu::TestStatus::pass("Pass");
}

/* ------------------------------------------------------------------------
 * vertex_outputs_*: many per-vertex user outputs plus built-ins.
 *
 * The fragment shader compares every flat input with the expected value of
 * its primitive and records mismatches per primitive.
 * ------------------------------------------------------------------------ */

struct VertexOutputsParams
{
    uint32_t userOutputs;
    bool clipDistance;
};

constexpr uint32_t kOutPrims = 8u;

void checkVertexOutputs(Context &context, VertexOutputsParams p)
{
    checkTaskMeshShaderSupportEXT(context, false, true);
    requireDynamicRendering(context);
    requireFragmentStores(context);
    const auto &props = context.getMeshShaderPropertiesEXT();
    if (props.maxMeshOutputComponents < (p.userOutputs + 1u + (p.clipDistance ? 1u : 0u)) * 4u ||
        context.getDeviceProperties().limits.maxFragmentInputComponents < p.userOutputs * 4u ||
        props.maxMeshOutputVertices < kOutPrims * 3u || props.maxMeshOutputMemorySize < 20480u)
        TCU_THROW(NotSupportedError, "Mesh output or fragment input limits too small");
    if (p.clipDistance && !context.getDeviceFeatures().shaderClipDistance)
        TCU_THROW(NotSupportedError, "shaderClipDistance not supported");
}

std::string outputValueFunction()
{
    return "uvec4 val(uint k,uint p){ return uvec4(p*0x9E3779B1u^k*0x01000193u,(p+1u)*(k+7u),(k<<16u)|p,"
           "0xA5000000u|(k<<8u)|p); }\n";
}

void initVertexOutputs(SourceCollections &dst, VertexOutputsParams p)
{
    const auto options = getMinMeshEXTBuildOptions(dst.usedVulkanVersion);
    std::ostringstream mesh;
    mesh << kMeshHeader << "layout(local_size_x=32) in;\n"
         << "layout(triangles,max_vertices=" << kOutPrims * 3u << ",max_primitives=" << kOutPrims << ") out;\n";
    for (uint32_t k = 0u; k < p.userOutputs; k++)
        mesh << "layout(location=" << k << ") flat out uvec4 o" << k << "[];\n";
    if (p.clipDistance)
        mesh << "out gl_MeshPerVertexEXT { vec4 gl_Position; float gl_ClipDistance[1]; } gl_MeshVerticesEXT[];\n";
    mesh
        << outputValueFunction() << "void main(){\n"
        << "  SetMeshOutputsEXT(" << kOutPrims * 3u << "u," << kOutPrims << "u);\n"
        << "  uint v=gl_LocalInvocationIndex;\n"
        << "  if(v<" << kOutPrims * 3u << "u){\n"
        << "    uint p=v/3u; uint c=v%3u;\n"
        << "    vec2 w=vec2(float(p%4u)*8.0,float(p/4u)*8.0)+(c==0u?vec2(0.5,0.5):c==1u?vec2(7.5,0.5):vec2(0.5,7.5));\n"
        << "    gl_MeshVerticesEXT[v].gl_Position=vec4(w.x/32.0*2.0-1.0,w.y/16.0*2.0-1.0,0.0,1.0);\n";
    if (p.clipDistance)
        mesh << "    gl_MeshVerticesEXT[v].gl_ClipDistance[0]=1.0;\n";
    for (uint32_t k = 0u; k < p.userOutputs; k++)
        mesh << "    o" << k << "[v]=val(" << k << "u,p);\n";
    mesh << "  }\n"
         << "  if(v<" << kOutPrims << "u) gl_PrimitiveTriangleIndicesEXT[v]=uvec3(v*3u,v*3u+1u,v*3u+2u);\n"
         << "}\n";
    dst.glslSources.add("mesh") << glu::MeshSource(mesh.str()) << options;

    std::ostringstream frag;
    frag << "#version 460\n";
    for (uint32_t k = 0u; k < p.userOutputs; k++)
        frag << "layout(location=" << k << ") flat in uvec4 i" << k << ";\n";
    frag << "layout(set=0,binding=0,std430) buffer B { uint stray; uint bad[" << kOutPrims << "]; uint frags["
         << kOutPrims << "]; } b;\n"
         << "layout(location=0) out vec4 o;\n"
         << outputValueFunction() << "void main(){\n"
         << "  uint p=i0.z&0xffffu;\n"
         << "  if(p>=" << kOutPrims << "u){ atomicAdd(b.stray,1u); o=vec4(0.0); return; }\n"
         << "  uint mask=0u;\n";
    for (uint32_t k = 0u; k < p.userOutputs; k++)
        frag << "  if(i" << k << "!=val(" << k << "u,p)) mask|=1u<<" << k << "u;\n";
    frag << "  atomicOr(b.bad[p],mask);\n"
         << "  atomicAdd(b.frags[p],1u);\n"
         << "  o=vec4(1.0);\n"
         << "}\n";
    dst.glslSources.add("frag") << glu::FragmentSource(frag.str()) << options;
}

tcu::TestStatus runVertexOutputs(Context &context, VertexOutputsParams p)
{
    DE_UNREF(p);
    const auto ctx             = context.getContextCommonData();
    const auto &binaries       = context.getBinaryCollection();
    const VkDeviceSize bufSize = (1u + 2u * kOutPrims) * sizeof(uint32_t);
    const auto buffer          = makeHostBuffer(ctx, bufSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    zeroBuffer(ctx, *buffer, bufSize);

    const TargetDesc desc{32u, 16u};
    Target target(context, desc);
    StorageBinding binding(ctx, VK_SHADER_STAGE_FRAGMENT_BIT, buffer->get());
    const auto layout = makePipelineLayout(ctx.vkd, ctx.device, *binding.layout);
    const auto mesh   = createShaderModule(ctx.vkd, ctx.device, binaries.get("mesh"));
    const auto frag   = createShaderModule(ctx.vkd, ctx.device, binaries.get("frag"));
    const std::vector<VkViewport> viewports(1u, makeViewport(desc.width, desc.height));
    const std::vector<VkRect2D> scissors(1u, makeRect2D(desc.width, desc.height));
    const auto pipeline = makePipeline(ctx.vkd, ctx.device, *layout,
                                       {{VK_SHADER_STAGE_MESH_BIT_EXT, *mesh}, {VK_SHADER_STAGE_FRAGMENT_BIT, *frag}},
                                       target, viewports, scissors);

    CommandPoolWithBuffer cmd(ctx.vkd, ctx.device, ctx.qfIndex);
    const auto cb = *cmd.cmdBuffer;
    beginCommandBuffer(ctx.vkd, cb);
    target.begin(cb, tcu::Vec4(0.0f));
    ctx.vkd.cmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, *pipeline);
    ctx.vkd.cmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, *layout, 0u, 1u, &binding.set.get(), 0u,
                                  nullptr);
    ctx.vkd.cmdDrawMeshTasksEXT(cb, 1u, 1u, 1u);
    target.end(cb);
    hostBarrier(ctx.vkd, cb);
    endCommandBuffer(ctx.vkd, cb);
    submitCommandsAndWait(ctx.vkd, ctx.device, ctx.queue, cb);

    invalidateAlloc(ctx.vkd, ctx.device, buffer->getAllocation());
    const auto values = reinterpret_cast<const uint32_t *>(buffer->getAllocation().getHostPtr());
    auto &log         = context.getTestContext().getLog();
    bool ok           = values[0] == 0u;
    for (uint32_t prim = 0u; prim < kOutPrims; prim++)
    {
        const uint32_t bad   = values[1u + prim];
        const uint32_t frags = values[1u + kOutPrims + prim];
        if (bad || !frags)
        {
            log << tcu::TestLog::Message << "primitive " << prim << ": " << frags
                << " fragments, mismatching locations mask 0x" << std::hex << bad << std::dec
                << tcu::TestLog::EndMessage;
            ok = false;
        }
    }
    if (values[0])
        log << tcu::TestLog::Message << values[0] << " fragments with a wrong primitive key in location 0"
            << tcu::TestLog::EndMessage;
    return ok ? tcu::TestStatus::pass("Pass") : tcu::TestStatus::fail("Wrong fragment inputs");
}

/* ------------------------------------------------------------------------
 * points_*: point primitives and polygon state.
 *
 * 64 points of size 1 at pixel centers. Each point has a flat color. The
 * expected image contains exactly those pixels.
 * ------------------------------------------------------------------------ */

enum class PointsMode
{
    BASIC,
    VIEWPORT_SUBSET,
    CULL_FRONT,
    CULL_BACK,
    CULL_FRONT_AND_BACK,
    PROVOKING_LAST,
    VARYING_SIZE,
};

constexpr uint32_t kPointsWidth  = 48u;
constexpr uint32_t kPointsHeight = 48u;
constexpr uint32_t kPointCount   = 64u;

tcu::IVec2 pointPixel(uint32_t v)
{
    return tcu::IVec2(4 + 2 * int(v % 8u), 4 + 2 * int(v / 8u));
}

tcu::Vec4 pointColor(uint32_t v)
{
    return tcu::Vec4(float(v * 3u + 20u) / 255.0f, float(250u - v * 3u) / 255.0f, float((v * 7u) & 255u) / 255.0f,
                     1.0f);
}

void checkPoints(Context &context, PointsMode mode)
{
    checkTaskMeshShaderSupportEXT(context, false, true);
    requireDynamicRendering(context);
    if (mode == PointsMode::VARYING_SIZE)
    {
        const auto &limits = context.getDeviceProperties().limits;
        if (!context.getDeviceFeatures().largePoints || limits.pointSizeRange[1] < 3.0f ||
            limits.pointSizeGranularity > 1.0f)
            TCU_THROW(NotSupportedError, "Point sizes 1 and 3 required");
    }
    if (mode == PointsMode::PROVOKING_LAST)
    {
        context.requireDeviceFunctionality("VK_EXT_provoking_vertex");
        if (!context.getProvokingVertexFeaturesEXT().provokingVertexLast)
            TCU_THROW(NotSupportedError, "provokingVertexLast not supported");
    }
}

void initPoints(SourceCollections &dst, PointsMode mode)
{
    const bool varying = mode == PointsMode::VARYING_SIZE;
    const auto options = getMinMeshEXTBuildOptions(dst.usedVulkanVersion);
    std::ostringstream mesh;
    mesh << kMeshHeader << "layout(local_size_x=" << kPointCount << ") in;\n"
         << "layout(points,max_vertices=" << kPointCount << ",max_primitives=" << kPointCount << ") out;\n"
         << "layout(push_constant) uniform PC { vec4 vp; float z; } pc;\n"
         << "layout(location=0) flat out vec4 color[];\n"
         << "void main(){\n"
         << "  SetMeshOutputsEXT(" << kPointCount << "u," << kPointCount << "u);\n"
         << "  uint v=gl_LocalInvocationIndex;\n"
         << "  vec2 w=vec2(4.5)+" << (varying ? "5.0" : "2.0") << "*vec2(v%8u,v/8u);\n"
         << "  gl_MeshVerticesEXT[v].gl_Position=vec4((w.x-pc.vp.x)/pc.vp.z*2.0-1.0,(w.y-pc.vp.y)/pc.vp.w*2.0-1.0,"
            "pc.z,1.0);\n"
         << "  gl_MeshVerticesEXT[v].gl_PointSize=" << (varying ? "1.0+2.0*float(v&1u)" : "1.0") << ";\n"
         << "  color[v]=vec4(float(v*3u+20u)/255.0,float(250u-v*3u)/255.0,float((v*7u)&255u)/255.0,1.0);\n"
         << "  gl_PrimitivePointIndicesEXT[v]=v;\n"
         << "}\n";
    dst.glslSources.add("mesh") << glu::MeshSource(mesh.str()) << options;
    dst.glslSources.add("frag") << glu::FragmentSource(
        "#version 460\nlayout(location=0) flat in vec4 color;\nlayout(location=0) out vec4 o;\n"
        "void main(){ o=color; }\n");
}

tcu::TestStatus runPoints(Context &context, PointsMode mode)
{
    const auto ctx       = context.getContextCommonData();
    const auto &binaries = context.getBinaryCollection();
    const TargetDesc desc{kPointsWidth, kPointsHeight};
    Target target(context, desc);

    const auto pcRange = makePushConstantRange(VK_SHADER_STAGE_MESH_BIT_EXT, 0u, 20u);
    const auto layout  = makePipelineLayout(ctx.vkd, ctx.device, VK_NULL_HANDLE, &pcRange);
    const auto mesh    = createShaderModule(ctx.vkd, ctx.device, binaries.get("mesh"));
    const auto frag    = createShaderModule(ctx.vkd, ctx.device, binaries.get("frag"));

    /* The subset viewport puts the right edge of the clip volume well inside the framebuffer. */
    const tcu::Vec4 vp = mode == PointsMode::VIEWPORT_SUBSET ?
                             tcu::Vec4(0.0f, 0.0f, 20.0f, 20.0f) :
                             tcu::Vec4(0.0f, 0.0f, float(kPointsWidth), float(kPointsHeight));
    const std::vector<VkViewport> viewports(1u, makeViewport(vp.x(), vp.y(), vp.z(), vp.w(), 0.0f, 1.0f));
    const std::vector<VkRect2D> scissors(1u, makeRect2D(kPointsWidth, kPointsHeight));

    VkPipelineRasterizationStateCreateInfo raster = initVulkanStructure();
    raster.polygonMode                            = VK_POLYGON_MODE_FILL;
    raster.cullMode  = mode == PointsMode::CULL_FRONT          ? VK_CULL_MODE_FRONT_BIT :
                       mode == PointsMode::CULL_BACK           ? VK_CULL_MODE_BACK_BIT :
                       mode == PointsMode::CULL_FRONT_AND_BACK ? VK_CULL_MODE_FRONT_AND_BACK :
                                                                 VK_CULL_MODE_NONE;
    raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    raster.lineWidth = 1.0f;
    VkPipelineRasterizationProvokingVertexStateCreateInfoEXT provoking = initVulkanStructure();
    provoking.provokingVertexMode                                      = VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT;
    if (mode == PointsMode::PROVOKING_LAST)
        raster.pNext = &provoking;

    const auto pipeline = makePipeline(ctx.vkd, ctx.device, *layout,
                                       {{VK_SHADER_STAGE_MESH_BIT_EXT, *mesh}, {VK_SHADER_STAGE_FRAGMENT_BIT, *frag}},
                                       target, viewports, scissors, &raster);

    CommandPoolWithBuffer cmd(ctx.vkd, ctx.device, ctx.qfIndex);
    const auto cb = *cmd.cmdBuffer;
    beginCommandBuffer(ctx.vkd, cb);
    target.begin(cb, tcu::Vec4(0.0f));
    ctx.vkd.cmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, *pipeline);
    const float constants[5] = {vp.x(), vp.y(), vp.z(), vp.w(), 0.25f};
    ctx.vkd.cmdPushConstants(cb, *layout, VK_SHADER_STAGE_MESH_BIT_EXT, 0u, sizeof(constants), constants);
    ctx.vkd.cmdDrawMeshTasksEXT(cb, 1u, 1u, 1u);
    target.end(cb);
    endCommandBuffer(ctx.vkd, cb);
    submitCommandsAndWait(ctx.vkd, ctx.device, ctx.queue, cb);

    tcu::TextureLevel reference(mapVkFormat(kColorFormat), int(kPointsWidth), int(kPointsHeight));
    tcu::clear(reference.getAccess(), tcu::Vec4(0.0f));
    for (uint32_t v = 0u; v < kPointCount; v++)
    {
        const bool varying = mode == PointsMode::VARYING_SIZE;
        const auto center  = varying ? tcu::IVec2(4 + 5 * int(v % 8u), 4 + 5 * int(v / 8u)) : pointPixel(v);
        const int radius   = varying && (v & 1u) ? 1 : 0;
        for (int dy = -radius; dy <= radius; ++dy)
            for (int dx = -radius; dx <= radius; ++dx)
                reference.getAccess().setPixel(pointColor(v), center.x() + dx, center.y() + dy);
    }
    if (!tcu::floatThresholdCompare(context.getTestContext().getLog(), "Points", "Point coverage and flat colors",
                                    reference.getAccess(), target.result(), tcu::Vec4(1.5f / 255.0f),
                                    tcu::COMPARE_LOG_ON_ERROR))
        return tcu::TestStatus::fail("Wrong point rasterization");
    return tcu::TestStatus::pass("Pass");
}

/* ------------------------------------------------------------------------
 * lines_bresenham_msaa: Bresenham lines with 4 samples.
 *
 * Draw a triangle with a vertex pipeline, then lines. The reference image
 * draws the lines with a vertex pipeline, the result with a mesh pipeline.
 * ------------------------------------------------------------------------ */

void checkLines(Context &context)
{
    checkTaskMeshShaderSupportEXT(context, false, true);
    requireDynamicRendering(context);
    if (!context.isDeviceFunctionalitySupported("VK_KHR_line_rasterization") &&
        !context.isDeviceFunctionalitySupported("VK_EXT_line_rasterization"))
        TCU_THROW(NotSupportedError, "Line rasterization extension not supported");
    if (!context.getLineRasterizationFeatures().bresenhamLines)
        TCU_THROW(NotSupportedError, "bresenhamLines not supported");
    if (!(context.getDeviceProperties().limits.framebufferColorSampleCounts & VK_SAMPLE_COUNT_4_BIT))
        TCU_THROW(NotSupportedError, "4 samples not supported");
}

std::string linePoints()
{
    return "const vec2 pts[16]=vec2[](vec2(1.3,2.7),vec2(30.6,9.1),vec2(3.2,30.4),vec2(28.9,1.6),"
           "vec2(15.5,0.8),vec2(17.2,31.1),vec2(0.9,16.3),vec2(31.2,14.7),vec2(5.1,5.4),vec2(26.3,27.8),"
           "vec2(2.4,24.9),vec2(12.6,3.3),vec2(20.1,30.2),vec2(29.7,20.6),vec2(8.8,12.2),vec2(24.4,18.9));\n";
}

void initLines(SourceCollections &dst)
{
    const auto options = getMinMeshEXTBuildOptions(dst.usedVulkanVersion);
    dst.glslSources.add("tri_vert") << glu::VertexSource(
        "#version 460\nvoid main(){\n"
        "vec2 p=gl_VertexIndex==0?vec2(20.0,2.0):gl_VertexIndex==1?vec2(30.0,2.0):vec2(30.0,8.0);\n"
        "gl_Position=vec4(p/32.0*2.0-1.0,0.0,1.0);}\n");
    dst.glslSources.add("line_vert") << glu::VertexSource("#version 460\n" + linePoints() +
                                                          "void main(){ gl_Position=vec4(pts[gl_VertexIndex]/"
                                                          "32.0*2.0-1.0,0.0,1.0); }\n");
    dst.glslSources.add("mesh") << glu::MeshSource(std::string(kMeshHeader) + "layout(local_size_x=16) in;\n" +
                                                   "layout(lines,max_vertices=16,max_primitives=8) out;\n" +
                                                   linePoints() +
                                                   "void main(){\n"
                                                   "  SetMeshOutputsEXT(16u,8u);\n"
                                                   "  uint i=gl_LocalInvocationIndex;\n"
                                                   "  gl_MeshVerticesEXT[i].gl_Position=vec4(pts[i]/32.0*2.0-1.0,"
                                                   "0.0,1.0);\n"
                                                   "  if(i<8u) gl_PrimitiveLineIndicesEXT[i]=uvec2(i*2u,i*2u+1u);\n"
                                                   "}\n")
                                << options;
    dst.glslSources.add("frag") << glu::FragmentSource(
        "#version 460\nlayout(location=0) out vec4 o;\nvoid main(){ o=vec4(1.0); }\n");
}

tcu::TestStatus runLines(Context &context)
{
    const auto ctx       = context.getContextCommonData();
    const auto &binaries = context.getBinaryCollection();
    TargetDesc desc{32u, 32u};
    desc.samples = VK_SAMPLE_COUNT_4_BIT;
    Target reference(context, desc);
    Target result(context, desc);

    const auto layout   = makePipelineLayout(ctx.vkd, ctx.device);
    const auto triVert  = createShaderModule(ctx.vkd, ctx.device, binaries.get("tri_vert"));
    const auto lineVert = createShaderModule(ctx.vkd, ctx.device, binaries.get("line_vert"));
    const auto mesh     = createShaderModule(ctx.vkd, ctx.device, binaries.get("mesh"));
    const auto frag     = createShaderModule(ctx.vkd, ctx.device, binaries.get("frag"));
    const std::vector<VkViewport> viewports(1u, makeViewport(desc.width, desc.height));
    const std::vector<VkRect2D> scissors(1u, makeRect2D(desc.width, desc.height));

    VkPipelineRasterizationLineStateCreateInfo lineState = initVulkanStructure();
    lineState.lineRasterizationMode                      = VK_LINE_RASTERIZATION_MODE_BRESENHAM;
    VkPipelineRasterizationStateCreateInfo raster        = initVulkanStructure(&lineState);
    raster.polygonMode                                   = VK_POLYGON_MODE_FILL;
    raster.cullMode                                      = VK_CULL_MODE_NONE;
    raster.lineWidth                                     = 1.0f;
    VkPipelineMultisampleStateCreateInfo multisample     = initVulkanStructure();
    multisample.rasterizationSamples                     = VK_SAMPLE_COUNT_4_BIT;

    /* Both targets have the same formats and sample count, so pipelines work with either. */
    const auto triPipe = makePipeline(
        ctx.vkd, ctx.device, *layout, {{VK_SHADER_STAGE_VERTEX_BIT, *triVert}, {VK_SHADER_STAGE_FRAGMENT_BIT, *frag}},
        reference, viewports, scissors, &raster, &multisample, nullptr, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
    const auto linePipe = makePipeline(
        ctx.vkd, ctx.device, *layout, {{VK_SHADER_STAGE_VERTEX_BIT, *lineVert}, {VK_SHADER_STAGE_FRAGMENT_BIT, *frag}},
        reference, viewports, scissors, &raster, &multisample, nullptr, VK_PRIMITIVE_TOPOLOGY_LINE_LIST);
    const auto meshPipe = makePipeline(ctx.vkd, ctx.device, *layout,
                                       {{VK_SHADER_STAGE_MESH_BIT_EXT, *mesh}, {VK_SHADER_STAGE_FRAGMENT_BIT, *frag}},
                                       result, viewports, scissors, &raster, &multisample);

    CommandPoolWithBuffer cmd(ctx.vkd, ctx.device, ctx.qfIndex);
    const auto cb = *cmd.cmdBuffer;
    beginCommandBuffer(ctx.vkd, cb);
    reference.begin(cb, tcu::Vec4(0.0f));
    ctx.vkd.cmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, *triPipe);
    ctx.vkd.cmdDraw(cb, 3u, 1u, 0u, 0u);
    ctx.vkd.cmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, *linePipe);
    ctx.vkd.cmdDraw(cb, 16u, 1u, 0u, 0u);
    reference.end(cb);
    result.begin(cb, tcu::Vec4(0.0f));
    ctx.vkd.cmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, *triPipe);
    ctx.vkd.cmdDraw(cb, 3u, 1u, 0u, 0u);
    ctx.vkd.cmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, *meshPipe);
    ctx.vkd.cmdDrawMeshTasksEXT(cb, 1u, 1u, 1u);
    result.end(cb);
    endCommandBuffer(ctx.vkd, cb);
    submitCommandsAndWait(ctx.vkd, ctx.device, ctx.queue, cb);

    if (!tcu::floatThresholdCompare(context.getTestContext().getLog(), "Lines",
                                    "Mesh lines (result) vs vertex shader lines (reference)", reference.result(),
                                    result.result(), tcu::Vec4(1.5f / 255.0f), tcu::COMPARE_LOG_ON_ERROR))
        return tcu::TestStatus::fail("Mesh Bresenham lines differ from vertex shader lines");
    return tcu::TestStatus::pass("Pass");
}

/* ------------------------------------------------------------------------
 * multiview_viewport_*: per-primitive viewport index that depends on the
 * view index.
 *
 * Four views, four viewports, one per quadrant. Every primitive covers its
 * whole viewport. Primitive i of view v selects viewport (i + v) % 4. The
 * fragment shader records which quadrants each primitive reached in each
 * view.
 * ------------------------------------------------------------------------ */

constexpr uint32_t kMvViews  = 4u;
constexpr uint32_t kMvPrims  = 128u;
constexpr uint32_t kMvGroups = 16u;

void checkMultiviewViewport(Context &context, bool shadingRate)
{
    checkTaskMeshShaderSupportEXT(context, false, true);
    requireDynamicRendering(context);
    requireFragmentStores(context);
    if (!context.getMeshShaderFeaturesEXT().multiviewMeshShader || !context.getMultiviewFeatures().multiview)
        TCU_THROW(NotSupportedError, "multiviewMeshShader not supported");
    if (context.getMeshShaderPropertiesEXT().maxMeshMultiviewViewCount < kMvViews)
        TCU_THROW(NotSupportedError, "maxMeshMultiviewViewCount too small");
    if (!context.getDeviceFeatures().multiViewport || context.getDeviceProperties().limits.maxViewports < 4u)
        TCU_THROW(NotSupportedError, "multiViewport not supported");
    if (shadingRate)
    {
        context.requireDeviceFunctionality("VK_KHR_fragment_shading_rate");
        if (!context.getFragmentShadingRateProperties().primitiveFragmentShadingRateWithMultipleViewports ||
            !context.getFragmentShadingRateFeatures().primitiveFragmentShadingRate ||
            !context.getMeshShaderFeaturesEXT().primitiveFragmentShadingRateMeshShader)
            TCU_THROW(NotSupportedError, "primitiveFragmentShadingRateMeshShader not supported");
    }
}

void initMultiviewViewport(SourceCollections &dst, bool shadingRate)
{
    const auto options = getMinMeshEXTBuildOptions(dst.usedVulkanVersion);
    std::ostringstream mesh;
    mesh << kMeshHeader << "#extension GL_EXT_multiview : require\n";
    if (shadingRate)
        mesh << "#extension GL_EXT_fragment_shading_rate : require\n";
    // Multiview pipelines must not declare Layer, even if it is never written.
    mesh << "perprimitiveEXT out gl_MeshPerPrimitiveEXT { int gl_ViewportIndex; ";
    if (shadingRate)
        mesh << "int gl_PrimitiveShadingRateEXT; ";
    mesh << "} gl_MeshPrimitivesEXT[];\n";
    mesh << "layout(local_size_x=" << kMvPrims << ") in;\n"
         << "layout(triangles,max_vertices=3,max_primitives=" << kMvPrims << ") out;\n"
         << "layout(location=0) perprimitiveEXT flat out uint pid[];\n"
         << "shared uint ids[" << kMvPrims << "];\n"
         << "void main(){\n"
         << "  SetMeshOutputsEXT(3u," << kMvPrims << "u);\n"
         << "  uint i=gl_LocalInvocationIndex;\n"
         << "  if(i<3u){ vec2 c=i==0u?vec2(-1.0,-1.0):i==1u?vec2(3.0,-1.0):vec2(-1.0,3.0);"
            " gl_MeshVerticesEXT[i].gl_Position=vec4(c,0.0,1.0); }\n"
         << "  gl_PrimitiveTriangleIndicesEXT[i]=uvec3(0u,1u,2u);\n"
         << "  ids[i]=gl_WorkGroupID.x*" << kMvPrims << "u+i;\n"
         << "  gl_MeshPrimitivesEXT[i].gl_ViewportIndex=int((i+uint(gl_ViewIndex))&3u);\n";
    if (shadingRate)
        mesh << "  gl_MeshPrimitivesEXT[i].gl_PrimitiveShadingRateEXT=0;\n";
    mesh << "  barrier();\n"
         << "  uint j=(i+1u)%" << kMvPrims << "u;\n"
         << "  pid[j]=ids[j];\n"
         << "}\n";
    dst.glslSources.add("mesh") << glu::MeshSource(mesh.str()) << options;

    std::ostringstream frag;
    frag << kMeshHeader << "#extension GL_EXT_multiview : require\n"
         << "layout(location=0) perprimitiveEXT flat in uint pid;\n"
         << "layout(set=0,binding=0,std430) buffer B { uint stray; uint res[]; } b;\n"
         << "layout(location=0) out vec4 o;\n"
         << "void main(){\n"
         << "  uint q=(gl_FragCoord.x>=16.0?1u:0u)+(gl_FragCoord.y>=16.0?2u:0u);\n"
         << "  if(pid<" << kMvPrims * kMvGroups << "u) atomicOr(b.res[uint(gl_ViewIndex)*" << kMvPrims * kMvGroups
         << "u+pid],1u<<q); else atomicAdd(b.stray,1u);\n"
         << "  o=vec4(1.0);\n"
         << "}\n";
    dst.glslSources.add("frag") << glu::FragmentSource(frag.str()) << options;
}

tcu::TestStatus runMultiviewViewport(Context &context, bool shadingRate)
{
    DE_UNREF(shadingRate);
    const auto ctx             = context.getContextCommonData();
    const auto &binaries       = context.getBinaryCollection();
    const uint32_t entries     = kMvViews * kMvPrims * kMvGroups;
    const VkDeviceSize bufSize = (1u + entries) * sizeof(uint32_t);
    const auto buffer          = makeHostBuffer(ctx, bufSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    zeroBuffer(ctx, *buffer, bufSize);

    TargetDesc desc{32u, 32u};
    desc.layers   = kMvViews;
    desc.viewMask = (1u << kMvViews) - 1u;
    Target target(context, desc);
    StorageBinding binding(ctx, VK_SHADER_STAGE_FRAGMENT_BIT, buffer->get());
    const auto layout = makePipelineLayout(ctx.vkd, ctx.device, *binding.layout);
    const auto mesh   = createShaderModule(ctx.vkd, ctx.device, binaries.get("mesh"));
    const auto frag   = createShaderModule(ctx.vkd, ctx.device, binaries.get("frag"));
    std::vector<VkViewport> viewports;
    std::vector<VkRect2D> scissors;
    for (uint32_t q = 0u; q < 4u; q++)
    {
        const float x = (q & 1u) ? 16.0f : 0.0f;
        const float y = (q & 2u) ? 16.0f : 0.0f;
        viewports.push_back(makeViewport(x, y, 16.0f, 16.0f, 0.0f, 1.0f));
        scissors.push_back(makeRect2D(int32_t(x), int32_t(y), 16u, 16u));
    }
    const auto pipeline = makePipeline(ctx.vkd, ctx.device, *layout,
                                       {{VK_SHADER_STAGE_MESH_BIT_EXT, *mesh}, {VK_SHADER_STAGE_FRAGMENT_BIT, *frag}},
                                       target, viewports, scissors);

    CommandPoolWithBuffer cmd(ctx.vkd, ctx.device, ctx.qfIndex);
    const auto cb = *cmd.cmdBuffer;
    beginCommandBuffer(ctx.vkd, cb);
    target.begin(cb, tcu::Vec4(0.0f));
    ctx.vkd.cmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, *pipeline);
    ctx.vkd.cmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, *layout, 0u, 1u, &binding.set.get(), 0u,
                                  nullptr);
    ctx.vkd.cmdDrawMeshTasksEXT(cb, kMvGroups, 1u, 1u);
    target.end(cb);
    hostBarrier(ctx.vkd, cb);
    endCommandBuffer(ctx.vkd, cb);
    submitCommandsAndWait(ctx.vkd, ctx.device, ctx.queue, cb);

    invalidateAlloc(ctx.vkd, ctx.device, buffer->getAllocation());
    const auto values        = reinterpret_cast<const uint32_t *>(buffer->getAllocation().getHostPtr());
    auto &log                = context.getTestContext().getLog();
    uint32_t wrong[kMvViews] = {};
    for (uint32_t view = 0u; view < kMvViews; view++)
        for (uint32_t pid = 0u; pid < kMvPrims * kMvGroups; pid++)
        {
            const uint32_t got      = values[1u + view * kMvPrims * kMvGroups + pid];
            const uint32_t expected = 1u << (((pid % kMvPrims) + view) & 3u);
            if (got == expected)
                continue;
            if (wrong[view] < 4u)
                log << tcu::TestLog::Message << "view " << view << " workgroup " << pid / kMvPrims << " primitive "
                    << pid % kMvPrims << ": quadrant mask 0x" << std::hex << got << ", expected 0x" << expected
                    << std::dec << tcu::TestLog::EndMessage;
            wrong[view]++;
        }
    bool ok = values[0] == 0u;
    for (uint32_t view = 0u; view < kMvViews; view++)
    {
        log << tcu::TestLog::Message << "view " << view << ": " << wrong[view] << " primitives in wrong viewports"
            << tcu::TestLog::EndMessage;
        ok = ok && wrong[view] == 0u;
    }
    if (values[0])
        log << tcu::TestLog::Message << values[0] << " stray fragments" << tcu::TestLog::EndMessage;
    return ok ? tcu::TestStatus::pass("Pass") : tcu::TestStatus::fail("Primitives reached wrong viewports");
}

/* ------------------------------------------------------------------------
 * *_primid_per_primitive: a fragment shader that reads gl_PrimitiveID and a
 * per-primitive user input, built as a separate pipeline library.
 *
 * Every primitive writes an explicit gl_PrimitiveID that differs from its
 * index, a per-primitive value and a per-vertex value. The fragment shader
 * writes all three to the color output.
 * ------------------------------------------------------------------------ */

enum class LibraryMode
{
    MONOLITHIC,
    FAST_LINKED,
    LINK_TIME_OPTIMIZED,
};

constexpr uint32_t kLibPrims = 16u;

void checkLibrary(Context &context, LibraryMode mode)
{
    checkTaskMeshShaderSupportEXT(context, false, true);
    requireDynamicRendering(context);
    /* glslang adds the Geometry capability to fragment shaders that read gl_PrimitiveID. */
    context.requireDeviceCoreFeature(DEVICE_CORE_FEATURE_GEOMETRY_SHADER);
    if (mode != LibraryMode::MONOLITHIC)
    {
        context.requireDeviceFunctionality("VK_EXT_graphics_pipeline_library");
        if (!context.getGraphicsPipelineLibraryFeaturesEXT().graphicsPipelineLibrary)
            TCU_THROW(NotSupportedError, "graphicsPipelineLibrary not supported");
    }
}

tcu::IVec2 libraryCellPixel(uint32_t p)
{
    return tcu::IVec2(int(p % 4u) * 4 + 1, int(p / 4u) * 4 + 1);
}

tcu::Vec4 libraryExpected(uint32_t p)
{
    return tcu::Vec4(float(p * 3u + 1u), float(p * 5u + 7u), float(200u - p * 3u), float(0x40u + p)) / 255.0f;
}

void initLibrary(SourceCollections &dst, LibraryMode mode)
{
    DE_UNREF(mode);
    const auto options = getMinMeshEXTBuildOptions(dst.usedVulkanVersion);
    std::ostringstream mesh;
    mesh << kMeshHeader << "layout(local_size_x=" << kLibPrims * 3u << ") in;\n"
         << "layout(triangles,max_vertices=" << kLibPrims * 3u << ",max_primitives=" << kLibPrims << ") out;\n"
         << "layout(location=0) flat out uint vtag[];\n"
         << "layout(location=1) perprimitiveEXT flat out uvec2 pdata[];\n"
         << "void main(){\n"
         << "  SetMeshOutputsEXT(" << kLibPrims * 3u << "u," << kLibPrims << "u);\n"
         << "  uint v=gl_LocalInvocationIndex; uint p=v/3u; uint c=v%3u;\n"
         << "  vec2 w=vec2(float(p%4u)*4.0,float(p/4u)*4.0)+(c==0u?vec2(0.5,0.5):c==1u?vec2(3.5,0.5):vec2(0.5,3.5));\n"
         << "  gl_MeshVerticesEXT[v].gl_Position=vec4(w/16.0*2.0-1.0,0.0,1.0);\n"
         << "  vtag[v]=0x40u+p;\n"
         << "  if(v<" << kLibPrims << "u){\n"
         << "    gl_PrimitiveTriangleIndicesEXT[v]=uvec3(v*3u,v*3u+1u,v*3u+2u);\n"
         << "    gl_MeshPrimitivesEXT[v].gl_PrimitiveID=int(v*3u+1u);\n"
         << "    pdata[v]=uvec2(v*5u+7u,200u-v*3u);\n"
         << "  }\n"
         << "}\n";
    dst.glslSources.add("mesh") << glu::MeshSource(mesh.str()) << options;

    dst.glslSources.add("frag") << glu::FragmentSource(
                                       std::string(kMeshHeader) +
                                       "layout(location=0) flat in uint vtag;\n"
                                       "layout(location=1) perprimitiveEXT flat in uvec2 pdata;\n"
                                       "layout(location=0) out vec4 o;\n"
                                       "void main(){ o=vec4(float(gl_PrimitiveID),float(pdata.x),float(pdata.y),"
                                       "float(vtag))/255.0; }\n")
                                << options;
}

VkGraphicsPipelineLibraryCreateInfoEXT makeLibraryInfo(VkGraphicsPipelineLibraryFlagsEXT flags, const void *pNext)
{
    VkGraphicsPipelineLibraryCreateInfoEXT info = initVulkanStructure(const_cast<void *>(pNext));
    info.flags                                  = flags;
    return info;
}

VkPipelineShaderStageCreateInfo makeStage(VkShaderStageFlagBits stage, VkShaderModule module)
{
    VkPipelineShaderStageCreateInfo info = initVulkanStructure();
    info.stage                           = stage;
    info.module                          = module;
    info.pName                           = "main";
    return info;
}

tcu::TestStatus runLibrary(Context &context, LibraryMode mode)
{
    const auto ctx       = context.getContextCommonData();
    const auto &binaries = context.getBinaryCollection();
    const TargetDesc desc{16u, 16u};
    Target target(context, desc);
    const auto layout = makePipelineLayout(ctx.vkd, ctx.device);
    const auto mesh   = createShaderModule(ctx.vkd, ctx.device, binaries.get("mesh"));
    const auto frag   = createShaderModule(ctx.vkd, ctx.device, binaries.get("frag"));
    const std::vector<VkViewport> viewports(1u, makeViewport(desc.width, desc.height));
    const std::vector<VkRect2D> scissors(1u, makeRect2D(desc.width, desc.height));

    Move<VkPipeline> pipeline;
    std::vector<Move<VkPipeline>> libraries;
    if (mode == LibraryMode::MONOLITHIC)
        pipeline = makePipeline(ctx.vkd, ctx.device, *layout,
                                {{VK_SHADER_STAGE_MESH_BIT_EXT, *mesh}, {VK_SHADER_STAGE_FRAGMENT_BIT, *frag}}, target,
                                viewports, scissors);
    else
    {
        const bool lto = mode == LibraryMode::LINK_TIME_OPTIMIZED;
        const VkPipelineCreateFlags libFlags =
            VK_PIPELINE_CREATE_LIBRARY_BIT_KHR |
            (lto ? (VkPipelineCreateFlags)VK_PIPELINE_CREATE_RETAIN_LINK_TIME_OPTIMIZATION_INFO_BIT_EXT : 0u);

        VkPipelineViewportStateCreateInfo viewportState     = initVulkanStructure();
        viewportState.viewportCount                         = 1u;
        viewportState.pViewports                            = viewports.data();
        viewportState.scissorCount                          = 1u;
        viewportState.pScissors                             = scissors.data();
        VkPipelineRasterizationStateCreateInfo raster       = initVulkanStructure();
        raster.polygonMode                                  = VK_POLYGON_MODE_FILL;
        raster.cullMode                                     = VK_CULL_MODE_NONE;
        raster.lineWidth                                    = 1.0f;
        VkPipelineMultisampleStateCreateInfo multisample    = initVulkanStructure();
        multisample.rasterizationSamples                    = VK_SAMPLE_COUNT_1_BIT;
        const VkPipelineDepthStencilStateCreateInfo depth   = initVulkanStructure();
        VkPipelineColorBlendAttachmentState blendAttachment = {};
        blendAttachment.colorWriteMask =
            VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        VkPipelineColorBlendStateCreateInfo blend = initVulkanStructure();
        blend.attachmentCount                     = 1u;
        blend.pAttachments                        = &blendAttachment;

        /* Pre-rasterization library with the mesh shader. */
        {
            auto libInfo         = makeLibraryInfo(VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT,
                                                   target.renderingCreateInfo());
            const auto meshStage = makeStage(VK_SHADER_STAGE_MESH_BIT_EXT, *mesh);
            VkGraphicsPipelineCreateInfo ci = initVulkanStructure(&libInfo);
            ci.flags                        = libFlags;
            ci.stageCount                   = 1u;
            ci.pStages                      = &meshStage;
            ci.pViewportState               = &viewportState;
            ci.pRasterizationState          = &raster;
            ci.layout                       = *layout;
            libraries.push_back(createGraphicsPipeline(ctx.vkd, ctx.device, VK_NULL_HANDLE, &ci));
        }
        /* Fragment shader library, compiled without knowledge of the mesh shader. */
        {
            auto libInfo =
                makeLibraryInfo(VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT, target.renderingCreateInfo());
            const auto fragStage            = makeStage(VK_SHADER_STAGE_FRAGMENT_BIT, *frag);
            VkGraphicsPipelineCreateInfo ci = initVulkanStructure(&libInfo);
            ci.flags                        = libFlags;
            ci.stageCount                   = 1u;
            ci.pStages                      = &fragStage;
            ci.pMultisampleState            = &multisample;
            ci.pDepthStencilState           = &depth;
            ci.layout                       = *layout;
            libraries.push_back(createGraphicsPipeline(ctx.vkd, ctx.device, VK_NULL_HANDLE, &ci));
        }
        /* Fragment output library. */
        {
            auto libInfo = makeLibraryInfo(VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT,
                                           target.renderingCreateInfo());
            VkGraphicsPipelineCreateInfo ci = initVulkanStructure(&libInfo);
            ci.flags                        = libFlags;
            ci.pMultisampleState            = &multisample;
            ci.pColorBlendState             = &blend;
            ci.layout                       = *layout;
            libraries.push_back(createGraphicsPipeline(ctx.vkd, ctx.device, VK_NULL_HANDLE, &ci));
        }

        std::vector<VkPipeline> handles;
        for (const auto &lib : libraries)
            handles.push_back(*lib);
        VkPipelineLibraryCreateInfoKHR linkInfo = initVulkanStructure();
        linkInfo.libraryCount                   = uint32_t(handles.size());
        linkInfo.pLibraries                     = handles.data();
        VkGraphicsPipelineCreateInfo ci         = initVulkanStructure(&linkInfo);
        ci.flags  = lto ? (VkPipelineCreateFlags)VK_PIPELINE_CREATE_LINK_TIME_OPTIMIZATION_BIT_EXT : 0u;
        ci.layout = *layout;
        pipeline  = createGraphicsPipeline(ctx.vkd, ctx.device, VK_NULL_HANDLE, &ci);
    }

    CommandPoolWithBuffer cmd(ctx.vkd, ctx.device, ctx.qfIndex);
    const auto cb = *cmd.cmdBuffer;
    beginCommandBuffer(ctx.vkd, cb);
    target.begin(cb, tcu::Vec4(0.0f));
    ctx.vkd.cmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, *pipeline);
    ctx.vkd.cmdDrawMeshTasksEXT(cb, 1u, 1u, 1u);
    target.end(cb);
    endCommandBuffer(ctx.vkd, cb);
    submitCommandsAndWait(ctx.vkd, ctx.device, ctx.queue, cb);

    const auto result = target.result();
    auto &log         = context.getTestContext().getLog();
    uint32_t wrong    = 0u;
    for (uint32_t p = 0u; p < kLibPrims; p++)
    {
        const auto pixel    = libraryCellPixel(p);
        const auto got      = result.getPixel(pixel.x(), pixel.y());
        const auto expected = libraryExpected(p);
        if (tcu::boolAll(tcu::lessThanEqual(tcu::abs(got - expected), tcu::Vec4(0.5f / 255.0f))))
            continue;
        log << tcu::TestLog::Message << "primitive " << p
            << ": got (primitive ID, per-primitive x, y, per-vertex) = " << got * 255.0f << ", expected "
            << expected * 255.0f << tcu::TestLog::EndMessage;
        wrong++;
    }
    return wrong ? tcu::TestStatus::fail(std::to_string(wrong) + " primitives with wrong fragment inputs") :
                   tcu::TestStatus::pass("Pass");
}

// Each primitive covers one viewport. Record its ID and coverage in the
// fragment shader so overlapping primitives cannot hide one another.
enum class EdgeKind
{
    VISIBILITY,
    COUNTS,
    VIEWS,
    RATE,
    TASK
};
struct EdgeCase
{
    const char *name;
    EdgeKind kind;
    uint32_t mode;
    uint32_t primitives;
    uint32_t localSize;
    uint32_t mask = 0u;

    bool task() const
    {
        return kind == EdgeKind::TASK || (kind == EdgeKind::VIEWS && mode == 5u);
    }
    bool rate() const
    {
        return kind == EdgeKind::RATE;
    }
    bool viewport() const
    {
        return rate() || mask != 0u;
    }
    uint32_t groups() const
    {
        return kind == EdgeKind::TASK ? 105u : (rate() ? 4u : 257u);
    }
    uint32_t slots() const
    {
        return kind == EdgeKind::TASK ? 30u : primitives;
    }
};

const EdgeCase edgeCases[] = {
    {"cull_primitive_31", EdgeKind::VISIBILITY, 0, 31, 1},
    {"cull_primitive_33", EdgeKind::VISIBILITY, 1, 33, 32},
    {"cull_primitive_63", EdgeKind::VISIBILITY, 2, 63, 64},
    {"cull_primitive_65", EdgeKind::VISIBILITY, 3, 65, 128},
    {"cull_primitive_127", EdgeKind::VISIBILITY, 0, 127, 32},
    {"cull_primitive_129", EdgeKind::VISIBILITY, 1, 129, 128},
    {"cull_primitive_255", EdgeKind::VISIBILITY, 2, 255, 64},
    {"cull_primitive_256", EdgeKind::VISIBILITY, 3, 256, 128},
    {"dynamic_output_counts", EdgeKind::COUNTS, 0, 128, 32},
    {"dynamic_output_empty_alternating", EdgeKind::COUNTS, 1, 128, 32},
    {"dynamic_output_shrink", EdgeKind::COUNTS, 2, 128, 64},
    {"dynamic_output_grow", EdgeKind::COUNTS, 3, 128, 64},
    {"dynamic_output_vertices_only", EdgeKind::COUNTS, 4, 128, 32},
    {"dynamic_output_independent_counts", EdgeKind::COUNTS, 5, 128, 32},
    {"multiview_sparse_02", EdgeKind::VIEWS, 0, 33, 32, 5},
    {"multiview_sparse_13", EdgeKind::VIEWS, 1, 33, 32, 10},
    {"multiview_high_only", EdgeKind::VIEWS, 2, 33, 32, 8},
    {"multiview_sparse_cull", EdgeKind::VIEWS, 3, 65, 64, 9},
    {"multiview_sparse_viewport_cull", EdgeKind::VIEWS, 4, 65, 64, 11},
    {"multiview_sparse_task", EdgeKind::VIEWS, 5, 33, 32, 5},
    {"viewport_shading_rate_nonzero", EdgeKind::RATE, 0, 64, 64},
    {"viewport_shading_rate_different_invocations", EdgeKind::RATE, 1, 127, 64},
    {"viewport_shading_rate_reverse_order", EdgeKind::RATE, 2, 31, 32},
    {"viewport_shading_rate_dynamic_index", EdgeKind::RATE, 3, 33, 32},
    {"viewport_shading_rate_partial_workgroup", EdgeKind::RATE, 4, 17, 128},
    {"viewport_shading_rate_user_shared_memory", EdgeKind::RATE, 5, 65, 32},
    {"task_dispatch_3d", EdgeKind::TASK, 0, 1, 32},
    {"task_emit_3d", EdgeKind::TASK, 1, 1, 32},
    {"task_emit_variable_3d", EdgeKind::TASK, 2, 1, 32},
    {"task_emit_zero_interleaved", EdgeKind::TASK, 3, 1, 32},
    {"task_emit_zero_last", EdgeKind::TASK, 4, 1, 32},
    {"task_payload_dynamic_index", EdgeKind::TASK, 5, 1, 32},
    {"task_payload_atomic", EdgeKind::TASK, 6, 1, 32},
    {"task_payload_unaligned_stride", EdgeKind::TASK, 7, 1, 32},
};

void checkEdge(Context &context, EdgeCase p)
{
    checkTaskMeshShaderSupportEXT(context, p.task(), true);
    requireDynamicRendering(context);
    requireFragmentStores(context);
    const auto &limits = context.getMeshShaderPropertiesEXT();
    if (limits.maxMeshOutputPrimitives < p.primitives || limits.maxMeshWorkGroupSize[0] < p.localSize ||
        limits.maxMeshWorkGroupInvocations < p.localSize || limits.maxMeshWorkGroupCount[0] < p.groups() ||
        limits.maxMeshWorkGroupTotalCount < p.groups())
        TCU_THROW(NotSupportedError, "Insufficient mesh limits");
    if (p.mask)
        checkMultiviewViewport(context, false);
    if (p.rate())
    {
        context.requireDeviceFunctionality("VK_KHR_fragment_shading_rate");
        const auto &features = context.getFragmentShadingRateFeatures();
        if (!features.primitiveFragmentShadingRate || !features.pipelineFragmentShadingRate ||
            !context.getMeshShaderFeaturesEXT().primitiveFragmentShadingRateMeshShader ||
            !context.getFragmentShadingRateProperties().primitiveFragmentShadingRateWithMultipleViewports ||
            !context.getDeviceFeatures().multiViewport || context.getDeviceProperties().limits.maxViewports < 4u)
            TCU_THROW(NotSupportedError, "Primitive fragment shading rate with multiple viewports required");
        const auto &vki     = context.getInstanceInterface();
        const auto physical = context.getPhysicalDevice();
        uint32_t count      = 0;
        VK_CHECK(vki.getPhysicalDeviceFragmentShadingRatesKHR(physical, &count, nullptr));
        std::vector<VkPhysicalDeviceFragmentShadingRateKHR> rates(
            count, {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_KHR, nullptr, 0u, {1, 1}});
        VK_CHECK(vki.getPhysicalDeviceFragmentShadingRatesKHR(physical, &count, rates.data()));
        for (const auto &rate : rates)
            if (rate.fragmentSize.width == 2 && rate.fragmentSize.height == 2 &&
                (rate.sampleCounts & VK_SAMPLE_COUNT_1_BIT))
                return;
        TCU_THROW(NotSupportedError, "2x2 fragments not supported");
    }
}

uint32_t countForGroup(uint32_t mode, uint32_t group)
{
    static const uint32_t edges[] = {0, 1, 2, 31, 32, 33, 63, 64, 65};
    static const uint32_t sizes[] = {0, 1, 64, 128};
    switch (mode)
    {
    case 0:
        return edges[group % 9];
    case 1:
        return (group % 2 == 0 ? 128u : 0u);
    case 2:
        return sizes[3 - group % 4];
    case 3:
        return sizes[group % 4];
    case 4:
        return (group % 2 == 0 ? 0u : 1u);
    default:
        return 1u + group % 128u;
    }
}

void initEdge(SourceCollections &dst, EdgeCase p)
{
    const auto options      = getMinMeshEXTBuildOptions(dst.usedVulkanVersion);
    const bool taskGrid     = p.kind == EdgeKind::TASK;
    const bool cull         = p.kind == EdgeKind::VISIBILITY || (p.mask && p.mode >= 3);
    const bool counts       = p.kind == EdgeKind::COUNTS;
    const uint32_t maxVerts = counts && p.mode == 5 ? 6u : 3u;
    std::ostringstream ms, fs;
    ms << kMeshHeader;
    fs << kMeshHeader;
    if (p.mask)
    {
        ms << "#extension GL_EXT_multiview : require\n";
        fs << "#extension GL_EXT_multiview : require\n";
    }
    if (p.rate())
    {
        ms << "#extension GL_EXT_fragment_shading_rate : require\n";
        fs << "#extension GL_EXT_fragment_shading_rate : require\n";
    }
    if (p.task())
    {
        const uint32_t words = taskGrid && p.mode == 5 ? 32u : (taskGrid && p.mode == 7 ? 5u : 1u);
        const std::string payload =
            "struct Payload { uint data[" + std::to_string(words) + "]; };\ntaskPayloadSharedEXT Payload payload;\n";
        std::ostringstream ts;
        ts << kMeshHeader << "layout(local_size_x=32) in;\n"
           << payload << "void main(){\n"
           << " uint g=gl_WorkGroupID.x+gl_NumWorkGroups.x*(gl_WorkGroupID.y+gl_NumWorkGroups.y*gl_WorkGroupID.z);\n"
           << " uint i=gl_LocalInvocationIndex;\n";
        if (taskGrid && p.mode == 6)
            ts << " if(i==0u) payload.data[0]=g*32u;\n barrier();\n atomicAdd(payload.data[0],1u);\n";
        else
            ts << " if(i<" << words << "u){uint k=(i+g)%" << words << "u; payload.data[k]=g^(k*37u);}\n";
        ts << " barrier();\n";
        if (taskGrid && p.mode == 1)
            ts << " EmitMeshTasksEXT(2u,3u,5u);\n";
        else if (taskGrid && p.mode == 2)
            ts << " EmitMeshTasksEXT(1u+g%3u,1u+g%2u,1u+g%5u);\n";
        else if (taskGrid && p.mode == 3)
            ts << " EmitMeshTasksEXT(2u,g%2u,3u);\n";
        else if (taskGrid && p.mode == 4)
            ts << " EmitMeshTasksEXT(1u,1u,g==104u?0u:2u);\n";
        else
            ts << " EmitMeshTasksEXT(1u,1u,1u);\n";
        ts << "}\n";
        dst.glslSources.add("task") << glu::TaskSource(ts.str()) << options;
        ms << payload;
    }
    ms << "layout(local_size_x=" << p.localSize << ") in;\n"
       << "layout(triangles,max_vertices=" << maxVerts << ",max_primitives=" << p.primitives << ") out;\n"
       << "layout(location=0) perprimitiveEXT flat out uint tag[];\n";
    if (p.viewport() || cull)
    {
        ms << "perprimitiveEXT out gl_MeshPerPrimitiveEXT { ";
        if (p.viewport())
            ms << "int gl_ViewportIndex; ";
        if (p.rate())
            ms << "int gl_PrimitiveShadingRateEXT; ";
        if (cull)
            ms << "bool gl_CullPrimitiveEXT; ";
        ms << "} gl_MeshPrimitivesEXT[];\n";
    }
    if (p.rate() && p.mode == 5)
        ms << "shared uint ids[32];\n";
    ms << "void main(){\n uint i=gl_LocalInvocationIndex;\n"
       << " uint view=" << (p.mask ? "uint(gl_ViewIndex)" : "0u") << ";\n"
       << " uint g=gl_WorkGroupID.x, child=0u;\n";
    if (p.task())
    {
        if (taskGrid && p.mode == 6)
            ms << " g=payload.data[0]/32u-1u; if((payload.data[0]%32u)!=0u) g=~0u;\n";
        else if (taskGrid && (p.mode == 5 || p.mode == 7))
            ms << " g=payload.data[0]; for(uint j=0u;j<payload.data.length();j++){uint "
                  "k=(j+g)%uint(payload.data.length()); if((payload.data[k]^(37u*k))!=g) g=~0u;}\n";
        else
            ms << " g=payload.data[0];\n";
        if (taskGrid)
        {
            ms << " uvec3 dims=";
            switch (p.mode)
            {
            case 1:
                ms << "uvec3(2,3,5)";
                break;
            case 2:
                ms << "uvec3(1u+g%3u,1u+g%2u,1u+g%5u)";
                break;
            case 3:
                ms << "uvec3(2,1,3)";
                break;
            case 4:
                ms << "uvec3(1,1,2)";
                break;
            default:
                ms << "uvec3(1)";
                break;
            }
            ms << ";\n if(any(notEqual(gl_NumWorkGroups,dims)) || any(greaterThanEqual(gl_WorkGroupID,dims))) g=~0u;\n"
               << " child=gl_WorkGroupID.x+dims.x*(gl_WorkGroupID.y+dims.y*gl_WorkGroupID.z);\n";
        }
    }
    ms << " uint n=" << p.primitives << "u, vertices=3u;\n";
    if (counts)
    {
        const char *expressions[] = {"uint[9](0,1,2,31,32,33,63,64,65)[g%9u]",
                                     "g%2u==0u?128u:0u",
                                     "uint[4](128,64,1,0)[g%4u]",
                                     "uint[4](0,1,64,128)[g%4u]",
                                     "g%2u",
                                     "1u+g%128u"};
        ms << " n=" << expressions[p.mode] << ";\n";
        if (p.mode == 5)
            ms << " vertices=3u+g%4u;\n";
        else if (p.mode != 4)
            ms << " if(n==0u) vertices=0u;\n";
    }
    if (p.rate() && p.mode == 5)
        ms << " ids[i]=(i+13u)%32u; barrier(); i=ids[i];\n";
    ms << " SetMeshOutputsEXT(vertices,n);\n"
       << " for(uint v=i;v<vertices;v+=gl_WorkGroupSize.x){\n"
       << "  vec2 pos=v==0u?vec2(-1,-1):v==1u?vec2(3,-1):vec2(-1,3);\n"
       << "  gl_MeshVerticesEXT[v].gl_Position=vec4(pos,0,1);\n }\n"
       << " for(uint j=i;j<n;j+=gl_WorkGroupSize.x){\n"
       << "  uint k=" << (p.rate() && p.mode == 3 ? "(j+g)%n" : "j") << ";\n"
       << "  gl_PrimitiveTriangleIndicesEXT[k]=uvec3(0,1,vertices-1u);\n"
       << "  tag[k]=g*" << p.slots() << "u+k+child;\n";
    if (cull)
    {
        if (p.mask)
            ms << "  gl_MeshPrimitivesEXT[k].gl_CullPrimitiveEXT=((k+view+g)&1u)!=0u;\n";
        else
            ms << "  uint pattern=(g+" << p.mode << "u)%5u;\n"
               << "  bool "
                  "visible=pattern==0u?k==0u:pattern==1u?k==n-1u:pattern==2u?((k&31u)==0u||(k&31u)==31u):pattern==3u?"
                  "false:((k+g)&1u)==0u;\n"
               << "  gl_MeshPrimitivesEXT[k].gl_CullPrimitiveEXT=!visible;\n";
    }
    const std::string viewport = "  gl_MeshPrimitivesEXT[k].gl_ViewportIndex=int((k+view+g)%4u);\n";
    if (p.viewport() && !(p.rate() && p.mode == 2))
        ms << viewport;
    if (p.rate())
    {
        ms << "  uint r=" << (p.mode == 1 ? "(k+17u)%n" : "k") << ";\n"
           << "  gl_MeshPrimitivesEXT[r].gl_PrimitiveShadingRateEXT=((r/4u+g)&1u)==0u?0:5;\n";
        if (p.mode == 2)
            ms << viewport;
    }
    ms << " }\n}\n";
    dst.glslSources.add("mesh") << glu::MeshSource(ms.str()) << options;
    const uint32_t entries = p.groups() * p.slots();
    fs << "layout(location=0) perprimitiveEXT flat in uint tag;\n"
       << "layout(set=0,binding=0,std430) buffer Results { uint stray; uint hits[]; } result;\n"
       << "layout(location=0) out vec4 color;\nvoid main(){\n"
       << " uint view=" << (p.mask ? "uint(gl_ViewIndex)" : "0u") << ";\n"
       << " uint g=tag/" << p.slots() << "u, k=tag%" << p.slots() << "u;\n"
       << " bool bad=tag>=" << entries << "u;\n";
    if (p.viewport())
        fs << " uint q=uint(gl_FragCoord.x>=4.0)+2u*uint(gl_FragCoord.y>=4.0);\n bad=bad || q!=(k+view+g)%4u;\n";
    if (p.rate())
        fs << " bad=bad || gl_ShadingRateEXT!=(((k/4u+g)&1u)==0u?0:5);\n";
    fs << " if(bad) atomicAdd(result.stray,1u);\n"
       << " else atomicAdd(result.hits[view*" << entries << "u+tag],1u);\n color=vec4(1);\n}\n";
    dst.glslSources.add("frag") << glu::FragmentSource(fs.str()) << options;
}

uint32_t expectedHits(EdgeCase p, uint32_t view, uint32_t group, uint32_t index)
{
    switch (p.kind)
    {
    case EdgeKind::VISIBILITY:
        switch ((group + p.mode) % 5u)
        {
        case 0:
            return index == 0;
        case 1:
            return index + 1 == p.primitives;
        case 2:
            return index % 32u == 0 || index % 32u == 31;
        case 3:
            return 0;
        default:
            return (index + group) % 2u == 0;
        }
    case EdgeKind::COUNTS:
        return index < countForGroup(p.mode, group);
    case EdgeKind::VIEWS:
        return (p.mask & (1u << view)) && (p.mode < 3 || (index + group + view) % 2u == 0) ? 16u : 0u;
    case EdgeKind::RATE:
        return 1u;
    case EdgeKind::TASK:
        switch (p.mode)
        {
        case 1:
            return index < 30;
        case 2:
            return index < (1 + group % 3) * (1 + group % 2) * (1 + group % 5);
        case 3:
            return index < 6 && group % 2;
        case 4:
            return index < 2 && group != 104;
        default:
            return index == 0;
        }
    }
    DE_FATAL("Unknown mesh case");
    return 0u;
}

tcu::TestStatus runEdge(Context &context, EdgeCase p)
{
    const auto ctx          = context.getContextCommonData();
    const auto &binaries    = context.getBinaryCollection();
    const uint32_t layers   = p.mask ? 4u : 1u;
    const uint32_t side     = p.viewport() ? 8u : 1u;
    const VkDeviceSize size = (1u + layers * p.groups() * p.slots()) * sizeof(uint32_t);
    const auto buffer       = makeHostBuffer(ctx, size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    zeroBuffer(ctx, *buffer, size);
    TargetDesc desc{side, side};
    desc.layers   = layers;
    desc.viewMask = p.mask;
    Target target(context, desc);
    StorageBinding binding(ctx, VK_SHADER_STAGE_FRAGMENT_BIT, buffer->get());
    const auto layout = makePipelineLayout(ctx.vkd, ctx.device, *binding.layout);
    const auto mesh   = createShaderModule(ctx.vkd, ctx.device, binaries.get("mesh"));
    const auto frag   = createShaderModule(ctx.vkd, ctx.device, binaries.get("frag"));
    Move<VkShaderModule> task;
    StageList stages;
    if (p.task())
    {
        task = createShaderModule(ctx.vkd, ctx.device, binaries.get("task"));
        stages.emplace_back(VK_SHADER_STAGE_TASK_BIT_EXT, *task);
    }
    stages.emplace_back(VK_SHADER_STAGE_MESH_BIT_EXT, *mesh);
    stages.emplace_back(VK_SHADER_STAGE_FRAGMENT_BIT, *frag);
    std::vector<VkViewport> viewports;
    std::vector<VkRect2D> scissors;
    const uint32_t extent = p.viewport() ? 4u : 1u;
    for (uint32_t q = 0; q < (p.viewport() ? 4u : 1u); ++q)
    {
        const int x = int(q % 2) * 4, y = int(q / 2) * 4;
        viewports.push_back(makeViewport(float(x), float(y), float(extent), float(extent), 0.0f, 1.0f));
        scissors.push_back(makeRect2D(x, y, extent, extent));
    }
    VkPipelineFragmentShadingRateStateCreateInfoKHR rate = initVulkanStructure();
    rate.fragmentSize                                    = {1u, 1u};
    rate.combinerOps[0]                                  = VK_FRAGMENT_SHADING_RATE_COMBINER_OP_REPLACE_KHR;
    rate.combinerOps[1]                                  = VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR;
    const auto pipeline =
        makePipeline(ctx.vkd, ctx.device, *layout, stages, target, viewports, scissors, nullptr, nullptr, nullptr,
                     VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, p.rate() ? &rate : nullptr);
    CommandPoolWithBuffer cmd(ctx.vkd, ctx.device, ctx.qfIndex);
    const auto cb = *cmd.cmdBuffer;
    beginCommandBuffer(ctx.vkd, cb);
    target.begin(cb, tcu::Vec4(0.0f));
    ctx.vkd.cmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, *pipeline);
    ctx.vkd.cmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, *layout, 0u, 1u, &binding.set.get(), 0u,
                                  nullptr);
    if (p.kind == EdgeKind::TASK)
        ctx.vkd.cmdDrawMeshTasksEXT(cb, 3, 5, 7);
    else
        ctx.vkd.cmdDrawMeshTasksEXT(cb, p.groups(), 1, 1);
    target.end(cb);
    hostBarrier(ctx.vkd, cb);
    endCommandBuffer(ctx.vkd, cb);
    submitCommandsAndWait(ctx.vkd, ctx.device, ctx.queue, cb);
    invalidateAlloc(ctx.vkd, ctx.device, buffer->getAllocation());
    const auto values = static_cast<const uint32_t *>(buffer->getAllocation().getHostPtr());
    auto &log         = context.getTestContext().getLog();
    uint32_t errors   = 0;
    for (uint32_t v = 0; v < layers; ++v)
        for (uint32_t g = 0; g < p.groups(); ++g)
            for (uint32_t k = 0; k < p.slots(); ++k)
            {
                const uint32_t got      = values[1 + (v * p.groups() + g) * p.slots() + k];
                const uint32_t expected = expectedHits(p, v, g, k);
                if ((p.rate() ? uint32_t(got != 0) : got) != expected && errors++ < 8)
                    log << tcu::TestLog::Message << "View " << v << ", group " << g << ", slot " << k << ": expected "
                        << expected << ", got " << got << tcu::TestLog::EndMessage;
            }
    if (values[0])
        log << tcu::TestLog::Message << values[0] << " fragments with invalid tag, viewport or shading rate"
            << tcu::TestLog::EndMessage;
    return (errors || values[0]) ? tcu::TestStatus::fail("Unexpected mesh output") : tcu::TestStatus::pass("Pass");
}

// Draw into three disjoint strips without changing the sample count or
// line mode. The reference uses conventional input assembly throughout.
enum class SwitchKind
{
    LINE_TRIANGLE,
    TRIANGLE_LINE,
    POINT_TRIANGLE,
    POINT_LINE,
    TASK,
    CULL
};
struct SwitchCase
{
    const char *name;
    SwitchKind kind;
    const char *sequence;
};
const SwitchCase switches[] = {
    {"mesh_line_triangle_msaa", SwitchKind::LINE_TRIANGLE, "ltt"},
    {"mesh_triangle_line_triangle_msaa", SwitchKind::TRIANGLE_LINE, "tlt"},
    {"mesh_point_triangle_point", SwitchKind::POINT_TRIANGLE, "ptp"},
    {"mesh_point_line_triangle", SwitchKind::POINT_LINE, "plt"},
    {"mesh_task_mesh", SwitchKind::TASK, "ttt"},
    {"mesh_cull_enable_disable", SwitchKind::CULL, "ttt"},
};

void checkSwitch(Context &context, SwitchCase p)
{
    checkTaskMeshShaderSupportEXT(context, p.kind == SwitchKind::TASK, true);
    requireDynamicRendering(context);
    if (std::strchr(p.sequence, 'l'))
        checkLines(context);
}

void initSwitch(SourceCollections &dst, SwitchCase p)
{
    const auto options = getMinMeshEXTBuildOptions(dst.usedVulkanVersion);
    dst.glslSources.add("frag") << glu::FragmentSource(
        "#version 460\nlayout(location=0) out vec4 color;\nvoid main(){color=vec4(1);}\n");
    if (p.kind == SwitchKind::TASK)
        dst.glslSources.add("task") << glu::TaskSource(
                                           std::string(kMeshHeader) +
                                           "layout(local_size_x=1) in;\nvoid main(){EmitMeshTasksEXT(1u,1u,1u);}\n")
                                    << options;
    for (uint32_t d = 0; d < 3; ++d)
    {
        const auto id              = std::to_string(d);
        const char shape           = p.sequence[d];
        const bool cull            = p.kind == SwitchKind::CULL && d != 1;
        const uint32_t verts       = shape == 'p' ? 1u : shape == 'l' ? 2u : 3u;
        const std::string topology = shape == 'p' ? "points" : shape == 'l' ? "lines" : "triangles";
        const std::string position =
            "vec4 position(uint i){vec2 xy=i==0u?vec2(2.5,2.5):i==1u?vec2(28.25,8.75):vec2(6.75,29.25);"
            "return vec4((xy+vec2(" +
            id + ".0*32.0,0))/vec2(48,16)-1.0,0,1);}\n";
        dst.glslSources.add("vert" + id) << glu::VertexSource(
            "#version 460\n" + position +
            "void main(){ gl_Position=position(uint(gl_VertexIndex)); gl_PointSize=1.0; }\n");
        std::ostringstream ms;
        ms << kMeshHeader << position << "layout(local_size_x=1) in;\nlayout(" << topology
           << ",max_vertices=" << (cull ? 6u : verts) << ",max_primitives=" << (cull ? 2 : 1) << ") out;\n"
           << "void main(){\n SetMeshOutputsEXT(" << (cull ? 6u : verts) << "u," << (cull ? 2 : 1) << "u);\n"
           << " for(uint i=0u;i<" << verts << "u;++i) gl_MeshVerticesEXT[i].gl_Position=position(i);\n";
        if (shape == 'p')
            ms << " gl_MeshVerticesEXT[0].gl_PointSize=1.0; gl_PrimitivePointIndicesEXT[0]=0u;\n";
        else if (shape == 'l')
            ms << " gl_PrimitiveLineIndicesEXT[0]=uvec2(0,1);\n";
        else
            ms << " gl_PrimitiveTriangleIndicesEXT[0]=uvec3(0,1,2);\n";
        if (cull)
            ms << " for(uint i=0u;i<3u;++i){vec4 pos=position(i); pos.y=-pos.y; "
                  "gl_MeshVerticesEXT[i+3u].gl_Position=pos;}\n gl_PrimitiveTriangleIndicesEXT[0]=uvec3(3,4,5); "
                  "gl_PrimitiveTriangleIndicesEXT[1]=uvec3(0,1,2);\n "
                  "gl_MeshPrimitivesEXT[0].gl_CullPrimitiveEXT=true;\n "
                  "gl_MeshPrimitivesEXT[1].gl_CullPrimitiveEXT=false;\n";
        ms << "}\n";
        dst.glslSources.add("mesh" + id) << glu::MeshSource(ms.str()) << options;
    }
}

tcu::TestStatus runSwitch(Context &context, SwitchCase p)
{
    const auto ctx       = context.getContextCommonData();
    const auto &binaries = context.getBinaryCollection();
    TargetDesc desc{96u, 32u};
    const bool lines = std::strchr(p.sequence, 'l') != nullptr;
    if (lines)
        desc.samples = VK_SAMPLE_COUNT_4_BIT;
    Target reference(context, desc), result(context, desc);
    const auto layout                               = makePipelineLayout(ctx.vkd, ctx.device);
    const auto frag                                 = createShaderModule(ctx.vkd, ctx.device, binaries.get("frag"));
    VkPipelineRasterizationLineStateCreateInfo line = initVulkanStructure();
    line.lineRasterizationMode                      = VK_LINE_RASTERIZATION_MODE_BRESENHAM_KHR;
    VkPipelineRasterizationStateCreateInfo raster   = initVulkanStructure();
    if (lines)
        raster.pNext = &line;
    raster.polygonMode                           = VK_POLYGON_MODE_FILL;
    raster.lineWidth                             = 1.0f;
    VkPipelineMultisampleStateCreateInfo samples = initVulkanStructure();
    samples.rasterizationSamples                 = desc.samples;
    const std::vector<VkViewport> viewports(1u, makeViewport(desc.width, desc.height));
    const std::vector<VkRect2D> scissors(1u, makeRect2D(desc.width, desc.height));
    Move<VkPipeline> pipelines[2][3];
    for (uint32_t pass = 0; pass < 2; ++pass)
        for (uint32_t d = 0; d < 3; ++d)
        {
            const char shape = p.sequence[d];
            auto topology    = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
            if (!pass && shape == 'l')
                topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
            if (!pass && shape == 'p')
                topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
            const auto shader = createShaderModule(
                ctx.vkd, ctx.device, binaries.get((std::string(pass ? "mesh" : "vert") + std::to_string(d)).c_str()));
            StageList stages;
            Move<VkShaderModule> task;
            if (pass && p.kind == SwitchKind::TASK && d == 1)
            {
                task = createShaderModule(ctx.vkd, ctx.device, binaries.get("task"));
                stages.emplace_back(VK_SHADER_STAGE_TASK_BIT_EXT, *task);
            }
            stages.emplace_back(pass ? VK_SHADER_STAGE_MESH_BIT_EXT : VK_SHADER_STAGE_VERTEX_BIT, *shader);
            stages.emplace_back(VK_SHADER_STAGE_FRAGMENT_BIT, *frag);
            pipelines[pass][d] = makePipeline(ctx.vkd, ctx.device, *layout, stages, reference, viewports, scissors,
                                              &raster, &samples, nullptr, topology);
        }
    CommandPoolWithBuffer cmd(ctx.vkd, ctx.device, ctx.qfIndex);
    const auto cb = *cmd.cmdBuffer;
    beginCommandBuffer(ctx.vkd, cb);
    for (uint32_t pass = 0; pass < 2; ++pass)
    {
        auto &target = pass ? result : reference;
        target.begin(cb, tcu::Vec4(0.0f));
        for (uint32_t d = 0; d < 3; ++d)
        {
            ctx.vkd.cmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, *pipelines[pass][d]);
            if (pass)
                ctx.vkd.cmdDrawMeshTasksEXT(cb, 1u, 1u, 1u);
            else
                ctx.vkd.cmdDraw(cb, p.sequence[d] == 'p' ? 1u : p.sequence[d] == 'l' ? 2u : 3u, 1u, 0u, 0u);
        }
        target.end(cb);
    }
    endCommandBuffer(ctx.vkd, cb);
    submitCommandsAndWait(ctx.vkd, ctx.device, ctx.queue, cb);
    if (!tcu::floatThresholdCompare(context.getTestContext().getLog(), "Transitions", "Mesh and conventional draws",
                                    reference.result(), result.result(), tcu::Vec4(1.5f / 255.0f),
                                    tcu::COMPARE_LOG_ON_ERROR))
        return tcu::TestStatus::fail("Unexpected coverage after a mesh pipeline change");
    return tcu::TestStatus::pass("Pass");
}

} // namespace

tcu::TestCaseGroup *createMeshShaderRegressionTestsEXT(tcu::TestContext &testCtx)
{
    de::MovePtr<tcu::TestCaseGroup> group(new tcu::TestCaseGroup(testCtx, "regression"));

    addFunctionCaseWithPrograms(group.get(), "compute_after_mesh", checkComputeAfter, initComputeAfter, runComputeAfter,
                                ComputeAfterParams{false, true});
    addFunctionCaseWithPrograms(group.get(), "compute_after_task_mesh", checkComputeAfter, initComputeAfter,
                                runComputeAfter, ComputeAfterParams{true, true});
    addFunctionCaseWithPrograms(group.get(), "compute_bound_before_mesh", checkComputeAfter, initComputeAfter,
                                runComputeAfter, ComputeAfterParams{false, false});

    for (const uint32_t primitives : {32u, 64u, 96u, 128u})
        addFunctionCaseWithPrograms(group.get(), ("cull_primitive_" + std::to_string(primitives)).c_str(), checkCull,
                                    initCull, runCull, primitives);

    for (const uint32_t outputs : {30u, 31u, 32u})
        for (const bool clip : {false, true})
            addFunctionCaseWithPrograms(
                group.get(), ("vertex_outputs_" + std::to_string(outputs) + (clip ? "_clip_distance" : "")).c_str(),
                checkVertexOutputs, initVertexOutputs, runVertexOutputs, VertexOutputsParams{outputs, clip});

    const struct
    {
        PointsMode mode;
        const char *name;
    } pointCases[] = {
        {PointsMode::BASIC, "points_basic"},
        {PointsMode::VARYING_SIZE, "points_varying_size"},
        {PointsMode::VIEWPORT_SUBSET, "points_viewport_subset"},
        {PointsMode::CULL_FRONT, "points_cull_front"},
        {PointsMode::CULL_BACK, "points_cull_back"},
        {PointsMode::CULL_FRONT_AND_BACK, "points_cull_front_and_back"},
        {PointsMode::PROVOKING_LAST, "points_provoking_last"},
    };
    for (const auto &c : pointCases)
        addFunctionCaseWithPrograms(group.get(), c.name, checkPoints, initPoints, runPoints, c.mode);

    addFunctionCaseWithPrograms(group.get(), "lines_bresenham_msaa", checkLines, initLines, runLines);

    addFunctionCaseWithPrograms(group.get(), "multiview_viewport", checkMultiviewViewport, initMultiviewViewport,
                                runMultiviewViewport, false);
    addFunctionCaseWithPrograms(group.get(), "multiview_viewport_shading_rate", checkMultiviewViewport,
                                initMultiviewViewport, runMultiviewViewport, true);

    addFunctionCaseWithPrograms(group.get(), "monolithic_primid_per_primitive", checkLibrary, initLibrary, runLibrary,
                                LibraryMode::MONOLITHIC);
    addFunctionCaseWithPrograms(group.get(), "fast_lib_primid_per_primitive", checkLibrary, initLibrary, runLibrary,
                                LibraryMode::FAST_LINKED);
    addFunctionCaseWithPrograms(group.get(), "optimized_lib_primid_per_primitive", checkLibrary, initLibrary,
                                runLibrary, LibraryMode::LINK_TIME_OPTIMIZED);

    for (const auto &p : edgeCases)
        addFunctionCaseWithPrograms(group.get(), p.name, checkEdge, initEdge, runEdge, p);
    for (const auto &p : switches)
        addFunctionCaseWithPrograms(group.get(), p.name, checkSwitch, initSwitch, runSwitch, p);

    return group.release();
}

} // namespace MeshShader
} // namespace vkt
