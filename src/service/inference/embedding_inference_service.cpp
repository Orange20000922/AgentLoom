#include "embedding_inference_service.h"
#include "request_validation.h"
#include "coroutine_task.h"
#include "coroutine_awaitable.h"
#include <openssl/evp.h>
#include <hiredis/hiredis.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <grpcpp/alarm.h>

namespace service {
namespace {
using namespace multimodal_inference;
using core::Status;
using core::ErrorCode;
using Row = std::vector<float>;
using Rows = std::vector<Row>;
using namespace std::chrono_literals;

// 文件流式摘要，分别哈希后再组合，避免边界歧义和路径依赖。
std::string Digest(std::string_view text, const std::filesystem::path& path = {}) {
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> md(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    if (!md || EVP_DigestInit_ex(md.get(), EVP_sha256(), nullptr) != 1) return {};
    if (!path.empty()) {
        std::ifstream input(path, std::ios::binary);
        std::array<char, 32768> buffer;
        while (input) {
            input.read(buffer.data(), buffer.size());
            if (EVP_DigestUpdate(md.get(), buffer.data(), input.gcount()) != 1) return {};
        }
        if (!input.eof() || input.bad()) return {};
    } else if (EVP_DigestUpdate(md.get(), text.data(), text.size()) != 1) return {};
    std::array<unsigned char, 32> bytes{};
    if (EVP_DigestFinal_ex(md.get(), bytes.data(), nullptr) != 1) return {};
    constexpr std::string_view hex = "0123456789abcdef";
    std::string result;
    for (auto b : bytes) {
        result += hex[b >> 4];
        result += hex[b & 15];
    }
    return result;
}

// hiredis C 接口的连接和回复均由 RAII 接管；二进制协议只复制等长 float32。
using Connection = std::unique_ptr<redisContext, decltype(&redisFree)>;
using Reply = std::unique_ptr<redisReply, decltype(&freeReplyObject)>;
Connection Connect(const std::string& host) {
    timeval timeout{0, 4000};
    Connection connection(redisConnectWithTimeout(host.c_str(), 6379, timeout), redisFree);
    if (connection && (connection->err || redisSetTimeout(connection.get(), timeout) != REDIS_OK))
        connection.reset();
    return connection;
}

Rows Lookup(const std::string& host, const std::vector<std::string>& keys, std::size_t dimension) {
    static_assert(sizeof(float) == 4);
    Rows rows(keys.size());
    auto connection = Connect(host);
    if (!connection) return rows;
    std::vector<const char*> args{"MGET"};
    for (auto& key : keys) args.push_back(key.c_str());
    Reply reply(static_cast<redisReply*>(redisCommandArgv(connection.get(), static_cast<int>(args.size()),
        args.data(), nullptr)), freeReplyObject);
    if (!reply || reply->type != REDIS_REPLY_ARRAY || reply->elements != keys.size()) return rows;
    for (std::size_t i = 0; i < keys.size(); ++i) {
        const auto& item = *reply->element[i];
        if (item.type != REDIS_REPLY_STRING || item.len != dimension * sizeof(float)) continue;
        rows[i].resize(dimension);
        std::memcpy(rows[i].data(), item.str, item.len);
        if (!std::all_of(rows[i].begin(), rows[i].end(), [](float x) { return std::isfinite(x); }))
            rows[i].clear();
    }
    return rows;
}

struct Batch {
    Rows rows;
    std::vector<std::string> keys;
    std::vector<std::size_t> misses;
    std::atomic_size_t remaining{0};
    std::mutex mutex;
    Status failure;
};

// 所有行先入队，再挂起一次；按原始下标回填，不占用推理线程等待子批次。
core::async::task<core::Result<bool>> Schedule(vector::EmbeddingBatchCoordinator& coordinator,
    const grpc_runtime::AsyncGrpcCallContext& context, const EmbedTextsRequest& request,
    std::shared_ptr<Batch> batch, std::size_t dimension, core::ThreadPool* cache, std::string host) {
    if (cache && !batch->keys.empty()) {
        // 定时器与 Redis 竞争同一次恢复；慢 DNS 或断连不会占用 gRPC/推理 worker。
        auto cached = co_await core::async::CallbackAwaiter<Rows>([&](auto done) {
            auto decided = std::make_shared<std::atomic_bool>(false);
            auto finish = [decided, done](Rows rows) {
                if (!decided->exchange(true)) done(std::move(rows));
            };
            auto timer = std::make_shared<grpc::Alarm>();
            timer->Set(std::chrono::system_clock::now() + 4ms, [timer, finish](bool) { finish({}); });
            auto status = cache->Submit([finish, host, keys = batch->keys, dimension, decided] {
                if (!decided->load()) finish(Lookup(host, keys, dimension));
            });
            if (!status.ok()) finish({});
            return Status::Ok();
        });
        if (cached.ok() && cached.value().size() == batch->rows.size()) batch->rows = std::move(cached).value();
    }
    if (context.stop_token.stop_requested()) co_return Status::Error(ErrorCode::Cancelled, "cancelled");
    if (std::chrono::system_clock::now() >= context.deadline)
        co_return Status::Error(ErrorCode::Timeout, "embedding deadline");
    for (std::size_t i = 0; i < batch->rows.size(); ++i)
        if (batch->rows[i].empty()) batch->misses.push_back(i);
    static std::atomic_uint64_t serial{0};
    const auto session = std::to_string(++serial);
    batch->remaining = batch->misses.size();
    if (batch->misses.empty()) co_return true;
    co_return co_await core::async::CallbackAwaiter<bool>([&](auto done) {
        for (auto i : batch->misses) {
            auto receive = [batch, i, done, dimension](core::Result<Row> row) {
                if (row.ok() && row.value().size() == dimension) {
                    batch->rows[i] = std::move(row).value();
                } else {
                    std::lock_guard lock(batch->mutex);
                    batch->failure = row.ok() ? Status::Error(ErrorCode::DataLoss, "embedding dimension mismatch")
                                              : row.status();
                }
                if (--batch->remaining == 0) {
                    if (batch->failure.ok()) done(true);
                    else done(batch->failure);
                }
            };
            auto status = coordinator.Submit({session, request.tenant_id(), {}, context.trace_id,
                request.texts(static_cast<int>(i)), receive, request.priority() == EMBED_PRIORITY_BACKGROUND});
            if (!status.ok()) receive(status);
        }
        return Status::Ok();
    });
}
}

core::Result<std::shared_ptr<EmbeddingInferenceService>> EmbeddingInferenceService::Load(
    const MultimodalServerOptions& options, core::ThreadPool& workers) {
    const auto& c = options.embedding;
    auto tokenizer_path = std::filesystem::u8path(c.tokenizer_path);
    vector::EmbeddingModelOptions model;
    model.model_path = std::filesystem::u8path(c.onnx_model_path);
    model.execution_provider = c.execution_provider;
    model.allow_cpu_fallback = c.allow_cpu_fallback;
    model.cuda_device_id = c.cuda_device_id;
    model.intra_op_num_threads = c.intra_op_num_threads;
    model.inter_op_num_threads = c.inter_op_num_threads;
    model.pooling = c.pooling_strategy == "cls" ? vector::PoolingStrategy::Cls : vector::PoolingStrategy::Mean;
    model.normalize = c.normalize;
    model.expected_dimension = c.expected_dimension;
    model.require_token_type_ids = c.require_token_type_ids;
    auto tokenizer = vector::HfTokenizer::LoadFromFile(tokenizer_path);
    if (!tokenizer.ok()) return tokenizer.status();
    auto loaded = vector::OnnxTextEmbeddingModel::Load(model);
    if (!loaded.ok()) return loaded.status();
    vector::EmbeddingPipelineOptions pipeline_options;
    pipeline_options.tokenizer_options.max_length = c.max_length;
    auto pipeline = std::make_shared<vector::EmbeddingPipeline>(
        std::make_shared<vector::HfTokenizer>(std::move(tokenizer).value()),
        std::shared_ptr<vector::IEmbeddingModel>(std::move(loaded).value()), pipeline_options);
    auto warm = pipeline->Encode("warmup");
    if (!warm.ok()) return warm.status();
    const auto dimension = warm.value().size();
    auto weights = Digest({}, model.model_path);
    // 本仓库导出的 MiniLM 将权重放在同名 .onnx.data 中，也属于模型内容。
    auto external = model.model_path;
    external += ".data";
    std::error_code ec;
    if (std::filesystem::exists(external, ec)) {
        auto data = Digest({}, external);
        if (data.empty() || weights.empty()) return Status::Error(ErrorCode::DataLoss, "external weights digest failed");
        weights = Digest(weights + data);
    }
    if (ec) return Status::Error(ErrorCode::DataLoss, ec.message());
    auto tokens = Digest({}, tokenizer_path);
    if (weights.empty() || tokens.empty()) return Status::Error(ErrorCode::DataLoss, "embedding digest failed");
    auto space = Digest(weights + tokens + ":" + c.pooling_strategy + ":" + std::to_string(c.normalize)
        + ":" + std::to_string(dimension) + ":" + std::to_string(c.max_length));
    auto service = std::make_shared<EmbeddingInferenceService>(options, workers,
        std::make_shared<vector::EmbeddingPipelineBatchProvider>(pipeline), space, dimension);
    if (auto status = service->Start(); !status.ok()) return status;
    return service;
}

EmbeddingInferenceService::EmbeddingInferenceService(const MultimodalServerOptions& options,
    core::ThreadPool& workers, std::shared_ptr<vector::IEmbeddingBatchProvider> provider,
    std::string space, std::size_t dimension)
    : auth_(options.auth), limits_(options.limits), space_(std::move(space)), dimension_(dimension),
      cache_host_(options.embedding.embedding_cache_redis_host),
      coordinator_(workers, std::move(provider), {options.embedding.batch_max_pending_requests,
          options.embedding.batch_max_size, std::chrono::milliseconds(options.embedding.batch_max_wait_ms),
          options.embedding.batch_max_inflight}) {}

Status EmbeddingInferenceService::Start() {
    if (space_.empty() || !dimension_) return Status::Error(ErrorCode::InvalidArgument, "invalid embedding space");
    if (!cache_host_.empty()) {
        cache_pool_ = std::make_shared<core::ThreadPool>(core::ThreadPoolOptions{2, 32, "embedding-cache"});
        if (!cache_pool_->Start().ok()) cache_pool_.reset();
    }
    return coordinator_.Start();
}

Status EmbeddingInferenceService::Handle(const grpc_runtime::AsyncGrpcCallContext&,
    const EmbedTextsRequest&, EmbedTextsResponse&) {
    return Status::Error(ErrorCode::Unimplemented, "EmbedTexts requires async dispatch");
}

Status EmbeddingInferenceService::HandleAsync(const grpc_runtime::AsyncGrpcCallContext& context,
    const EmbedTextsRequest& request, EmbedTextsResponse& response, AsyncCompletion completion) {
    std::vector<std::pair<std::string, std::string>> metadata;
    for (auto& entry : context.metadata) metadata.emplace_back(entry.key, entry.value);
    auto auth = request_validation::ValidateAuthMetadata(metadata, auth_);
    if (!auth.ok) return Status::Error(ErrorCode::PermissionDenied, auth.error);
    if (!request.expected_space_id().empty() && request.expected_space_id() != space_)
        return Status::Error(ErrorCode::FailedPrecondition, "embedding space mismatch");
    if (request.tenant_id().size() > 256 || !request.texts_size() || request.texts_size() > limits_.max_batch_size ||
        !EmbedPriority_IsValid(request.priority())) return Status::Error(ErrorCode::InvalidArgument, "invalid batch");
    for (auto& text : request.texts()) {
        if (text.empty() || text.size() > limits_.max_prompt_bytes)
            return Status::Error(ErrorCode::InvalidArgument, "invalid embedding text length");
    }
    auto batch = std::make_shared<Batch>();
    batch->rows.resize(request.texts_size());
    if (cache_pool_ && !request.tenant_id().empty() && request.tenant_id().find('\0') == std::string::npos) {
        for (auto& text : request.texts()) {
            auto hash = Digest(text);
            if (hash.empty()) { batch->keys.clear(); break; }
            batch->keys.push_back("ets:emb:v1:" + request.tenant_id() + ":" + space_ + ":" + hash);
        }
    }
    Schedule(coordinator_, context, request, batch, dimension_, cache_pool_.get(), cache_host_).Start(
        [this, batch, &context, &response, completion = std::move(completion)](core::Result<core::Result<bool>> r) {
            if (!r.ok()) return completion(r.status());
            if (!r.value().ok()) return completion(r.value().status());
            if (context.stop_token.stop_requested()) return completion(Status::Error(ErrorCode::Cancelled, "cancelled"));
            if (std::chrono::system_clock::now() >= context.deadline)
                return completion(Status::Error(ErrorCode::Timeout, "embedding deadline"));
            response.set_dimension(static_cast<uint32_t>(dimension_));
            response.set_batch_size(static_cast<uint32_t>(batch->rows.size()));
            response.set_embedding_space_id(space_);
            response.set_cache_hit_any(batch->misses.size() < batch->rows.size());
            for (auto& row : batch->rows) response.mutable_embeddings()->Add(row.begin(), row.end());
            if (!batch->keys.empty() && !batch->misses.empty()) {
                cache_pool_->Submit([batch, host = cache_host_] {
                    auto connection = Connect(host);
                    if (!connection) return;
                    for (auto i : batch->misses) {
                        auto& row = batch->rows[i];
                        Reply reply(static_cast<redisReply*>(redisCommand(connection.get(), "SETEX %s 3600 %b",
                            batch->keys[i].c_str(), reinterpret_cast<const char*>(row.data()), row.size() * sizeof(float))),
                            freeReplyObject);
                        if (!reply) break;
                    }
                });
            }
            completion(Status::Ok());
        });
    return Status::Ok();
}
}
