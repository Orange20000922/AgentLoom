#pragma once

#include "async_emotion_grpc_service.h"
#include "embedding_batch_coordinator.h"
#include "server_options.h"

namespace service {

// 预热完成后才向组合根交付服务；测试和其他推理后端可注入同一批处理接口。
class EmbeddingInferenceService final : public server::grpc_service::EmbedHandler {
public:
    static core::Result<std::shared_ptr<EmbeddingInferenceService>> Load(
        const MultimodalServerOptions& options, core::ThreadPool& workers);
    EmbeddingInferenceService(const MultimodalServerOptions& options, core::ThreadPool& workers,
        std::shared_ptr<vector::IEmbeddingBatchProvider> provider, std::string space, std::size_t dimension);
    core::Status Start();
    const std::string& SpaceId() const noexcept { return space_; }
    core::Status Handle(const grpc_runtime::AsyncGrpcCallContext&,
        const multimodal_inference::EmbedTextsRequest&, multimodal_inference::EmbedTextsResponse&) override;
    core::Status HandleAsync(const grpc_runtime::AsyncGrpcCallContext& context,
        const multimodal_inference::EmbedTextsRequest& request,
        multimodal_inference::EmbedTextsResponse& response, AsyncCompletion completion) override;
private:
    const request_validation::AuthOptions auth_;
    const request_validation::RequestLimits limits_;
    const std::string space_;
    const std::size_t dimension_;
    const std::string cache_host_;
    std::shared_ptr<core::ThreadPool> cache_pool_;
    vector::EmbeddingBatchCoordinator coordinator_;
};
}
