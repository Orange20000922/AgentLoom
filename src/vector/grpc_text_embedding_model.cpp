#include "grpc_text_embedding_model.h"
#include "coroutine_awaitable.h"
#include "trace_context.h"
#include "grpc_status.h"

namespace vector {
namespace {
using namespace multimodal_inference;
using core::ErrorCode;
using core::Status;

core::async::task<core::Result<EmbeddingBatch>> RunRpc(
    std::shared_ptr<MultimodalInference::Stub> stub, GrpcEmbeddingOptions options,
    EmbedTextsRequest request, std::string trace) {
    grpc::ClientContext context;
    if (!trace.empty() && trace != "-") context.AddMetadata("x-trace-id", trace);
    if (!options.token.empty()) context.AddMetadata(options.auth_header, options.token);
    context.set_deadline(std::chrono::system_clock::now() + options.timeout);
    EmbedTextsResponse response;
    // gRPC 借用的 context、请求与响应均由协程帧持有到回调结束。
    auto rpc = co_await core::async::CallbackAwaiter<grpc::Status>([&](auto done) {
        stub->async()->EmbedTexts(&context, &request, &response,
            [done](grpc::Status status) { done(std::move(status)); });
        return Status::Ok();
    });
    if (!rpc.ok()) co_return rpc.status();
    if (!rpc.value().ok()) co_return grpc_runtime::ToCoreStatus(rpc.value());
    if (!response.error().empty()) co_return Status::Error(ErrorCode::InternalError, response.error());
    if (response.embedding_space_id().empty() || (!options.expected_space_id.empty() &&
        response.embedding_space_id() != options.expected_space_id)) {
        co_return Status::Error(ErrorCode::FailedPrecondition, "embedding space mismatch");
    }
    if (!response.dimension() || response.batch_size() != request.texts_size() ||
        (options.dimension && options.dimension != response.dimension()) ||
        std::uint64_t(response.dimension()) * response.batch_size() != response.embeddings_size()) {
        co_return Status::Error(ErrorCode::DataLoss, "invalid embedding shape");
    }
    co_return EmbeddingBatch{response.batch_size(), response.dimension(),
        {response.embeddings().begin(), response.embeddings().end()}};
}
}

GrpcTextEmbeddingModel::GrpcTextEmbeddingModel(
    std::shared_ptr<grpc::ChannelInterface> channel, GrpcEmbeddingOptions options)
    : stub_(multimodal_inference::MultimodalInference::NewStub(std::move(channel))),
      options_(std::move(options)) {}

core::async::task<core::Result<EmbeddingBatch>> GrpcTextEmbeddingModel::EncodeAsync(
    std::span<const std::string_view> texts, std::string trace_id) const {
    multimodal_inference::EmbedTextsRequest request;
    for (auto text : texts) request.add_texts(std::string(text));
    request.set_priority(options_.priority);
    request.set_expected_space_id(options_.expected_space_id);
    request.set_tenant_id(options_.tenant_id);
    if (trace_id.empty()) trace_id = core::CurrentTraceId();
    return RunRpc(stub_, options_, std::move(request), std::move(trace_id));
}

void GrpcTextEmbeddingModel::StartBatch(std::span<const std::string_view> texts, Completion done) const {
    EncodeAsync(texts).Start([done = std::move(done)](core::Result<core::Result<EmbeddingBatch>> result) {
        if (result.ok()) done(std::move(result).value());
        else done(result.status());
    });
}

core::Result<EmbeddingBatch> GrpcTextEmbeddingModel::EncodeBatch(
    std::span<const std::string_view> texts) const {
    // 仅旧同步接口等待，异步调用方直接 co_await EncodeAsync。
    return EncodeAsync(texts).get();
}
}
