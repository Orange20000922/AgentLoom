#pragma once

#include "embedding_pipeline.h"
#include "coroutine_task.h"
#include "multimodal_inference.grpc.pb.h"

namespace vector {

struct GrpcEmbeddingOptions {
    std::string expected_space_id;
    std::size_t dimension = 0;
    PoolingStrategy pooling = PoolingStrategy::Mean;
    bool normalize = true;
    std::string tenant_id = "default";
    multimodal_inference::EmbedPriority priority = multimodal_inference::EMBED_PRIORITY_ONLINE;
    std::chrono::milliseconds timeout{2000};
    std::string token;
    std::string auth_header = "x-agent-auth";
};

class GrpcTextEmbeddingModel final : public ITextEmbeddingModel {
public:
    GrpcTextEmbeddingModel(std::shared_ptr<grpc::ChannelInterface> channel, GrpcEmbeddingOptions options);
    // 启动前复制输入与 stub；挂起期间无需持有模型或调用方的 string_view。
    core::async::task<core::Result<EmbeddingBatch>> EncodeAsync(
        std::span<const std::string_view> texts, std::string trace_id = {}) const;
    void StartBatch(std::span<const std::string_view> texts, Completion done) const override;
    core::Result<EmbeddingBatch> EncodeBatch(std::span<const std::string_view> texts) const override;
    std::size_t Dimension() const noexcept override { return options_.dimension; }
    PoolingStrategy Pooling() const noexcept override { return options_.pooling; }
    bool Normalized() const noexcept override { return options_.normalize; }
private:
    std::shared_ptr<multimodal_inference::MultimodalInference::Stub> stub_;
    GrpcEmbeddingOptions options_;
};
}
