#include "async_emotion_grpc_service.h"
#include "embedding_inference_service.h"
#include "grpc_text_embedding_model.h"

#include <grpcpp/create_channel.h>
#include <grpcpp/security/credentials.h>
#include <grpcpp/server.h>
#include <grpcpp/server_builder.h>

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <stdexcept>
#include <utility>

namespace {

using namespace std::chrono_literals;
using EmotionHandler = grpc_runtime::IAsyncUnaryRpcHandler<
    multimodal_inference::EmotionRequest,
    multimodal_inference::EmotionResponse>;

class GrpcServerHarness {
public:
    explicit GrpcServerHarness(grpc::Service& service) {
        grpc::ServerBuilder builder;
        int selected_port = 0;
        builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &selected_port);
        builder.RegisterService(&service);
        server_ = builder.BuildAndStart();
        if (!server_ || selected_port <= 0) {
            throw std::runtime_error("failed to start async gRPC test server");
        }
        channel_ = grpc::CreateChannel(
            "127.0.0.1:" + std::to_string(selected_port),
            grpc::InsecureChannelCredentials());
    }

    ~GrpcServerHarness() {
        if (server_) {
            server_->Shutdown();
            server_->Wait();
        }
    }

    std::shared_ptr<grpc::Channel> channel() const { return channel_; }

private:
    std::unique_ptr<grpc::Server> server_;
    std::shared_ptr<grpc::Channel> channel_;
};

class LambdaEmotionHandler final : public EmotionHandler {
public:
    using Callback = std::function<core::Status(
        const grpc_runtime::AsyncGrpcCallContext&,
        const multimodal_inference::EmotionRequest&,
        multimodal_inference::EmotionResponse&)>;

    explicit LambdaEmotionHandler(Callback callback)
        : callback_(std::move(callback)) {}

    core::Status Handle(const grpc_runtime::AsyncGrpcCallContext& context,
                        const multimodal_inference::EmotionRequest& request,
                        multimodal_inference::EmotionResponse& response) override {
        return callback_(context, request, response);
    }

private:
    Callback callback_;
};

class DeferredEmotionHandler final : public EmotionHandler {
public:
    DeferredEmotionHandler(
        std::promise<void>& entered,
        std::shared_future<void> release)
        : entered_(entered), release_(std::move(release)) {}

    core::Status Handle(
        const grpc_runtime::AsyncGrpcCallContext&,
        const multimodal_inference::EmotionRequest&,
        multimodal_inference::EmotionResponse&) override {
        return core::Status::Error(
            core::ErrorCode::InternalError,
            "deferred handler must use HandleAsync");
    }

    core::Status HandleAsync(
        const grpc_runtime::AsyncGrpcCallContext&,
        const multimodal_inference::EmotionRequest&,
        multimodal_inference::EmotionResponse& response,
        AsyncCompletion completion) override {
        response.add_emotion_logits(0.5f);
        entered_.set_value();
        std::thread([release = release_, completion = std::move(completion)]() mutable {
            release.wait();
            completion(core::Status::Ok());
        }).detach();
        return core::Status::Ok();
    }

private:
    std::promise<void>& entered_;
    std::shared_future<void> release_;
};

multimodal_inference::EmotionRequest Request() {
    multimodal_inference::EmotionRequest request;
    request.add_input_ids(1);
    return request;
}

std::shared_ptr<core::ThreadPool> StartedPool(std::size_t workers = 1) {
    core::ThreadPoolOptions options;
    options.worker_count = workers;
    options.name = "async-grpc-runtime-test";
    auto pool = std::make_shared<core::ThreadPool>(std::move(options));
    EXPECT_TRUE(pool->Start().ok());
    return pool;
}

std::shared_ptr<grpc_runtime::AsyncGrpcRuntime> CreateRuntime(
    std::shared_ptr<core::ThreadPool> pool,
    grpc_runtime::AsyncGrpcRuntimeOptions options = {}) {
    auto runtime = grpc_runtime::AsyncGrpcRuntime::Create(std::move(pool), std::move(options));
    EXPECT_TRUE(runtime.ok()) << runtime.status().message();
    return std::move(runtime).value();
}

// 只替换模型计算；真实 loopback、认证、批调度、协程客户端均参与闭环。
class TestEmbeddingProvider final : public vector::IEmbeddingBatchProvider {
public:
    core::Result<vector::EmbeddingBatch> EncodeBatch(std::span<const std::string_view> texts) const override {
        vector::EmbeddingBatch result{texts.size(), 2};
        for (auto text : texts) {
            if (text == "slow") std::this_thread::sleep_for(100ms);
            result.embeddings.push_back(static_cast<float>(text.size()));
            result.embeddings.push_back(1.0f);
        }
        return result;
    }
};

TEST(AsyncGrpcRuntimeTest, EmbedTextsCoroutineRoundTripChecksSpaceShapeAuthAndDeadline) {
    auto pool = StartedPool(2);
    MultimodalServerOptions config;
    config.auth.token = "test-token";
    auto handler = std::make_shared<service::EmbeddingInferenceService>(config, *pool,
        std::make_shared<TestEmbeddingProvider>(), "space-v1", 2);
    ASSERT_TRUE(handler->Start().ok());
    server::grpc_service::AsyncEmotionGrpcService service(CreateRuntime(pool), nullptr, nullptr, handler);
    GrpcServerHarness harness(service);
    vector::GrpcEmbeddingOptions options;
    options.expected_space_id = "space-v1";
    options.dimension = 2;
    options.token = config.auth.token;
    const std::string_view texts[]{"a", "bbb"};
    for (auto priority : {multimodal_inference::EMBED_PRIORITY_ONLINE,
                          multimodal_inference::EMBED_PRIORITY_BACKGROUND}) {
        options.priority = priority;
        auto client = std::make_shared<vector::GrpcTextEmbeddingModel>(harness.channel(), options);
        auto result = client->EncodeAsync(texts, "trace-embedding").get();
        ASSERT_TRUE(result.ok()) << result.status().message();
        EXPECT_EQ(result.value().dimension, 2u);
        EXPECT_EQ(result.value().batch_size, 2u);
        EXPECT_EQ(result.value().embeddings, (std::vector<float>{1, 1, 3, 1}));
        vector::EmbeddingPipeline pipeline(client);
        auto single = pipeline.Encode("abcd");
        ASSERT_TRUE(single.ok());
        EXPECT_EQ(single.value().front(), 4.0f);
    }
    auto run = [&] { return vector::GrpcTextEmbeddingModel(harness.channel(), options).EncodeBatch(texts); };
    options.dimension = 3;
    EXPECT_EQ(run().status().code(), core::ErrorCode::DataLoss);
    options.dimension = 2;
    options.expected_space_id = "different";
    EXPECT_EQ(run().status().code(), core::ErrorCode::FailedPrecondition);
    options.expected_space_id = "space-v1";
    options.token.clear();
    EXPECT_EQ(run().status().code(), core::ErrorCode::PermissionDenied);
    options.token = config.auth.token;
    options.timeout = 10ms;
    const std::string_view slow[]{"slow"};
    auto timeout = vector::GrpcTextEmbeddingModel(harness.channel(), options).EncodeAsync(slow).get();
    EXPECT_EQ(timeout.status().code(), core::ErrorCode::Timeout);
}

TEST(AsyncGrpcRuntimeTest, RemoteBatchReleasesOnlyWorkerAndBypassesUnreachableCache) {
    // 客户端和服务端共用唯一 worker：若远程微批同步等待，服务端将无法接单。
    auto pool = StartedPool(1);
    MultimodalServerOptions config;
    config.embedding.embedding_cache_redis_host = "127.0.0.256";
    auto handler = std::make_shared<service::EmbeddingInferenceService>(config, *pool,
        std::make_shared<TestEmbeddingProvider>(), "space", 2);
    ASSERT_TRUE(handler->Start().ok());
    server::grpc_service::AsyncEmotionGrpcService service(CreateRuntime(pool), nullptr, nullptr, handler);
    GrpcServerHarness harness(service);
    vector::GrpcEmbeddingOptions options;
    options.expected_space_id = "space";
    auto client = std::make_shared<vector::GrpcTextEmbeddingModel>(harness.channel(), options);
    auto pipeline = std::make_shared<vector::EmbeddingPipeline>(client);
    vector::EmbeddingBatchCoordinator coordinator(*pool,
        std::make_shared<vector::EmbeddingPipelineBatchProvider>(pipeline));
    ASSERT_TRUE(coordinator.Start().ok());
    std::promise<core::Result<std::vector<float>>> promise;
    auto future = promise.get_future();
    ASSERT_TRUE(coordinator.Submit({.session_id = "session", .trace_id = "trace-one", .text = "abc",
        .completion = [&](auto result) { promise.set_value(std::move(result)); }}).ok());
    ASSERT_EQ(future.wait_for(3s), std::future_status::ready);
    auto result = future.get();
    ASSERT_TRUE(result.ok()) << result.status().message();
    EXPECT_EQ(result.value(), (std::vector<float>{3, 1}));
}

TEST(AsyncGrpcRuntimeTest, RealMiniLmEmbeddingMatchesLocalPipeline) {
    // 可选本地模型资产；缺失时明确跳过，不下载也不拉起容器。
    auto root = std::filesystem::path(__FILE__).parent_path().parent_path().parent_path() / "onnx_models/minilm";
    if (!std::filesystem::exists(root / "model.onnx") || !std::filesystem::exists(root / "tokenizer.json"))
        GTEST_SKIP() << "MiniLM assets unavailable";
    auto pool = StartedPool(2);
    MultimodalServerOptions config;
    config.embedding.onnx_model_path = (root / "model.onnx").string();
    config.embedding.tokenizer_path = (root / "tokenizer.json").string();
    config.embedding.execution_provider = "cpu";
    config.embedding.expected_dimension = 384;
    config.embedding.intra_op_num_threads = 2;
    auto loaded = service::EmbeddingInferenceService::Load(config, *pool);
    ASSERT_TRUE(loaded.ok()) << loaded.status().message();
    ASSERT_EQ(loaded.value()->SpaceId().size(), 64u);
    server::grpc_service::AsyncEmotionGrpcService service(CreateRuntime(pool), nullptr, nullptr, loaded.value());
    GrpcServerHarness harness(service);
    vector::GrpcEmbeddingOptions options;
    options.expected_space_id = loaded.value()->SpaceId();
    options.dimension = 384;
    vector::GrpcTextEmbeddingModel client(harness.channel(), options);
    const std::string_view texts[]{"你好", "hello"};
    auto result = client.EncodeBatch(texts);
    ASSERT_TRUE(result.ok()) << result.status().message();
    EXPECT_EQ(result.value().embeddings.size(), 768u);
    auto tokenizer = vector::HfTokenizer::LoadFromFile(root / "tokenizer.json");
    ASSERT_TRUE(tokenizer.ok());
    vector::EmbeddingModelOptions local;
    local.model_path = root / "model.onnx";
    local.execution_provider = "cpu";
    local.intra_op_num_threads = 2;
    auto model = vector::OnnxTextEmbeddingModel::Load(local);
    ASSERT_TRUE(model.ok());
    vector::EmbeddingPipeline pipeline(std::make_shared<vector::HfTokenizer>(std::move(tokenizer).value()),
        std::shared_ptr<vector::IEmbeddingModel>(std::move(model).value()));
    auto reference = pipeline.EncodeBatch(texts);
    ASSERT_TRUE(reference.ok());
    ASSERT_EQ(reference.value().embeddings.size(), result.value().embeddings.size());
    for (std::size_t i = 0; i < result.value().embeddings.size(); ++i)
        EXPECT_NEAR(reference.value().embeddings[i], result.value().embeddings[i], 1e-5f);
}

TEST(AsyncGrpcRuntimeTest, RejectsInvalidRuntimeConfiguration) {
    auto missing_pool = grpc_runtime::AsyncGrpcRuntime::Create(nullptr);
    EXPECT_EQ(missing_pool.status().code(), core::ErrorCode::InvalidArgument);

    grpc_runtime::AsyncGrpcRuntimeOptions options;
    options.max_inflight_calls = 0;
    auto zero_capacity = grpc_runtime::AsyncGrpcRuntime::Create(StartedPool(), options);
    EXPECT_EQ(zero_capacity.status().code(), core::ErrorCode::InvalidArgument);
}

TEST(AsyncGrpcRuntimeTest, PropagatesTraceDeadlineAndResponse) {
    auto pool = StartedPool();
    auto runtime = CreateRuntime(pool);
    std::optional<grpc_runtime::AsyncGrpcCallContext> observed_context;
    auto handler = std::make_shared<LambdaEmotionHandler>(
        [&observed_context](const auto& context, const auto&, auto& response) {
            observed_context = context;
            response.add_emotion_logits(0.75f);
            return core::Status::Ok();
        });
    server::grpc_service::AsyncEmotionGrpcService service(
        runtime, handler);
    GrpcServerHarness server(service);
    auto stub = multimodal_inference::MultimodalInference::NewStub(server.channel());

    grpc::ClientContext context;
    context.AddMetadata("x-trace-id", "async-trace-1");
    context.set_deadline(std::chrono::system_clock::now() + 5s);
    multimodal_inference::EmotionResponse response;
    const auto status = stub->PredictEmotion(&context, Request(), &response);

    ASSERT_TRUE(status.ok()) << status.error_message();
    ASSERT_TRUE(observed_context.has_value());
    EXPECT_EQ(observed_context->trace_id, "async-trace-1");
    EXPECT_EQ(observed_context->method_name, "PredictEmotion");
    EXPECT_GT(observed_context->deadline, std::chrono::system_clock::now());
    ASSERT_EQ(response.emotion_logits_size(), 1);
    EXPECT_FLOAT_EQ(response.emotion_logits(0), 0.75f);
    pool->Shutdown(true);
}

TEST(AsyncGrpcRuntimeTest, DeferredHandlerReleasesWorkerUntilCompletion) {
    auto pool = StartedPool(1);
    auto runtime = CreateRuntime(pool);
    std::promise<void> entered;
    auto entered_future = entered.get_future();
    std::promise<void> release;
    auto handler = std::make_shared<DeferredEmotionHandler>(
        entered,
        release.get_future().share());
    server::grpc_service::AsyncEmotionGrpcService service(runtime, handler);
    GrpcServerHarness server(service);
    auto stub = multimodal_inference::MultimodalInference::NewStub(server.channel());

    grpc::ClientContext context;
    multimodal_inference::EmotionResponse response;
    grpc::Status status;
    std::thread client([&] {
        status = stub->PredictEmotion(&context, Request(), &response);
    });
    ASSERT_EQ(entered_future.wait_for(2s), std::future_status::ready);

    std::promise<void> worker_available;
    auto worker_available_future = worker_available.get_future();
    ASSERT_TRUE(pool->Submit([&worker_available](auto&) {
        worker_available.set_value();
        return core::Status::Ok();
    }).ok());
    EXPECT_EQ(worker_available_future.wait_for(1s), std::future_status::ready);

    release.set_value();
    client.join();
    ASSERT_TRUE(status.ok()) << status.error_message();
    ASSERT_EQ(response.emotion_logits_size(), 1);
    EXPECT_FLOAT_EQ(response.emotion_logits(0), 0.5f);
    pool->Shutdown(true);
}

TEST(AsyncGrpcRuntimeTest, RejectsWhenInflightLimitReached) {
    auto pool = StartedPool();
    grpc_runtime::AsyncGrpcRuntimeOptions options;
    options.max_inflight_calls = 1;
    auto runtime = CreateRuntime(pool, options);
    std::mutex mutex;
    std::condition_variable entered_cv;
    std::condition_variable release_cv;
    bool entered = false;
    bool release = false;
    auto handler = std::make_shared<LambdaEmotionHandler>(
        [&](const auto&, const auto&, auto&) {
            std::unique_lock lock(mutex);
            entered = true;
            entered_cv.notify_all();
            release_cv.wait(lock, [&] { return release; });
            return core::Status::Ok();
        });
    server::grpc_service::AsyncEmotionGrpcService service(runtime, handler);
    GrpcServerHarness server(service);
    auto stub = multimodal_inference::MultimodalInference::NewStub(server.channel());

    grpc::ClientContext first_context;
    multimodal_inference::EmotionResponse first_response;
    grpc::Status first_status;
    std::thread first_client([&] {
        first_status = stub->PredictEmotion(&first_context, Request(), &first_response);
    });

    {
        std::unique_lock lock(mutex);
        ASSERT_TRUE(entered_cv.wait_for(lock, 2s, [&] { return entered; }));
    }

    grpc::ClientContext second_context;
    multimodal_inference::EmotionResponse second_response;
    const auto second_status = stub->PredictEmotion(&second_context, Request(), &second_response);
    EXPECT_EQ(second_status.error_code(), grpc::StatusCode::RESOURCE_EXHAUSTED);

    {
        std::lock_guard lock(mutex);
        release = true;
    }
    release_cv.notify_all();
    first_client.join();
    EXPECT_TRUE(first_status.ok()) << first_status.error_message();

    const auto snapshot = runtime->Snapshot();
    EXPECT_EQ(snapshot.rejected_calls, 1);
    pool->Shutdown(true);
}

TEST(AsyncGrpcRuntimeTest, CancellationRequestsStopToken) {
    auto pool = StartedPool();
    auto runtime = CreateRuntime(pool);
    std::mutex mutex;
    std::condition_variable entered_cv;
    std::condition_variable cancelled_cv;
    bool entered = false;
    bool cancelled = false;
    auto handler = std::make_shared<LambdaEmotionHandler>(
        [&](const auto& context, const auto&, auto&) {
            {
                std::lock_guard lock(mutex);
                entered = true;
            }
            entered_cv.notify_all();
            while (!context.stop_token.stop_requested()) {
                std::this_thread::sleep_for(2ms);
            }
            {
                std::lock_guard lock(mutex);
                cancelled = true;
            }
            cancelled_cv.notify_all();
            return core::Status::Error(core::ErrorCode::Cancelled, "client cancelled");
        });
    server::grpc_service::AsyncEmotionGrpcService service(runtime, handler);
    GrpcServerHarness server(service);
    auto stub = multimodal_inference::MultimodalInference::NewStub(server.channel());

    grpc::ClientContext context;
    multimodal_inference::EmotionResponse response;
    grpc::Status status;
    std::thread client([&] {
        status = stub->PredictEmotion(&context, Request(), &response);
    });
    {
        std::unique_lock lock(mutex);
        ASSERT_TRUE(entered_cv.wait_for(lock, 2s, [&] { return entered; }));
    }
    context.TryCancel();
    {
        std::unique_lock lock(mutex);
        EXPECT_TRUE(cancelled_cv.wait_for(lock, 2s, [&] { return cancelled; }));
    }
    client.join();
    EXPECT_EQ(status.error_code(), grpc::StatusCode::CANCELLED);
    pool->Shutdown(true);
}

TEST(AsyncGrpcRuntimeTest, CancelsQueuedCallBeforeWorkerStarts) {
    auto pool = StartedPool();
    grpc_runtime::AsyncGrpcRuntimeOptions options;
    options.max_inflight_calls = 2;
    auto runtime = CreateRuntime(pool, options);
    std::mutex mutex;
    std::condition_variable entered_cv;
    std::condition_variable release_cv;
    bool first_entered = false;
    bool release_first = false;
    std::atomic<int> handler_calls{0};
    auto handler = std::make_shared<LambdaEmotionHandler>(
        [&](const auto&, const auto&, auto&) {
            const int call_index = handler_calls.fetch_add(1, std::memory_order_relaxed);
            if (call_index != 0) {
                return core::Status::Ok();
            }
            std::unique_lock lock(mutex);
            first_entered = true;
            entered_cv.notify_all();
            release_cv.wait(lock, [&] { return release_first; });
            return core::Status::Ok();
        });
    server::grpc_service::AsyncEmotionGrpcService service(runtime, handler);
    GrpcServerHarness server(service);
    auto stub = multimodal_inference::MultimodalInference::NewStub(server.channel());

    grpc::ClientContext first_context;
    multimodal_inference::EmotionResponse first_response;
    grpc::Status first_status;
    std::thread first_client([&] {
        first_status = stub->PredictEmotion(&first_context, Request(), &first_response);
    });
    {
        std::unique_lock lock(mutex);
        ASSERT_TRUE(entered_cv.wait_for(lock, 2s, [&] { return first_entered; }));
    }

    grpc::ClientContext queued_context;
    multimodal_inference::EmotionResponse queued_response;
    grpc::Status queued_status;
    std::thread queued_client([&] {
        queued_status = stub->PredictEmotion(&queued_context, Request(), &queued_response);
    });
    const auto queued_deadline = std::chrono::steady_clock::now() + 2s;
    while (runtime->Snapshot().inflight_calls != 2 &&
           std::chrono::steady_clock::now() < queued_deadline) {
        std::this_thread::sleep_for(2ms);
    }
    ASSERT_EQ(runtime->Snapshot().inflight_calls, 2u);
    queued_context.TryCancel();

    const auto cancellation_deadline = std::chrono::steady_clock::now() + 2s;
    auto cancellation_snapshot = runtime->Snapshot();
    while (cancellation_snapshot.cancelled_calls != 1 &&
           std::chrono::steady_clock::now() < cancellation_deadline) {
        std::this_thread::sleep_for(2ms);
        cancellation_snapshot = runtime->Snapshot();
    }
    ASSERT_EQ(cancellation_snapshot.cancelled_calls, 1u);
    queued_client.join();
    EXPECT_EQ(queued_status.error_code(), grpc::StatusCode::CANCELLED);
    EXPECT_EQ(handler_calls.load(std::memory_order_relaxed), 1);

    {
        std::lock_guard lock(mutex);
        release_first = true;
    }
    release_cv.notify_all();
    first_client.join();
    EXPECT_TRUE(first_status.ok()) << first_status.error_message();

    const auto completion_deadline = std::chrono::steady_clock::now() + 2s;
    auto snapshot = runtime->Snapshot();
    while ((snapshot.completed_calls != 2 || snapshot.inflight_calls != 0) &&
           std::chrono::steady_clock::now() < completion_deadline) {
        std::this_thread::sleep_for(2ms);
        snapshot = runtime->Snapshot();
    }
    EXPECT_EQ(snapshot.inflight_calls, 0);
    EXPECT_EQ(snapshot.cancelled_calls, 1);
    EXPECT_EQ(snapshot.completed_calls, 2);
    pool->Shutdown(true);
}

TEST(AsyncGrpcRuntimeTest, FinishesQueuedCallWhenThreadPoolDiscardsIt) {
    auto pool = StartedPool();
    grpc_runtime::AsyncGrpcRuntimeOptions options;
    options.max_inflight_calls = 2;
    auto runtime = CreateRuntime(pool, options);
    std::mutex mutex;
    std::condition_variable entered_cv;
    std::condition_variable release_cv;
    bool first_entered = false;
    bool release_first = false;
    std::atomic<int> handler_calls{0};
    auto handler = std::make_shared<LambdaEmotionHandler>(
        [&](const auto&, const auto&, auto&) {
            const int call_index = handler_calls.fetch_add(1, std::memory_order_relaxed);
            if (call_index != 0) {
                return core::Status::Ok();
            }
            std::unique_lock lock(mutex);
            first_entered = true;
            entered_cv.notify_all();
            release_cv.wait(lock, [&] { return release_first; });
            return core::Status::Ok();
        });
    server::grpc_service::AsyncEmotionGrpcService service(runtime, handler);
    GrpcServerHarness server(service);
    auto stub = multimodal_inference::MultimodalInference::NewStub(server.channel());

    grpc::ClientContext first_context;
    multimodal_inference::EmotionResponse first_response;
    grpc::Status first_status;
    std::thread first_client([&] {
        first_status = stub->PredictEmotion(&first_context, Request(), &first_response);
    });
    {
        std::unique_lock lock(mutex);
        ASSERT_TRUE(entered_cv.wait_for(lock, 2s, [&] { return first_entered; }));
    }

    grpc::ClientContext queued_context;
    multimodal_inference::EmotionResponse queued_response;
    grpc::Status queued_status;
    std::thread queued_client([&] {
        queued_status = stub->PredictEmotion(&queued_context, Request(), &queued_response);
    });
    const auto queued_deadline = std::chrono::steady_clock::now() + 2s;
    while (runtime->Snapshot().inflight_calls != 2 &&
           std::chrono::steady_clock::now() < queued_deadline) {
        std::this_thread::sleep_for(2ms);
    }
    ASSERT_EQ(runtime->Snapshot().inflight_calls, 2u);

    std::thread shutdown_thread([&] {
        pool->Shutdown(false);
    });
    queued_client.join();
    EXPECT_EQ(queued_status.error_code(), grpc::StatusCode::UNAVAILABLE);
    EXPECT_EQ(handler_calls.load(std::memory_order_relaxed), 1);

    {
        std::lock_guard lock(mutex);
        release_first = true;
    }
    release_cv.notify_all();
    first_client.join();
    shutdown_thread.join();
    EXPECT_TRUE(first_status.ok()) << first_status.error_message();

    const auto snapshot = runtime->Snapshot();
    EXPECT_EQ(snapshot.inflight_calls, 0);
    EXPECT_EQ(snapshot.completed_calls, 2);
    EXPECT_EQ(snapshot.failed_calls, 1);
    pool->Shutdown(true);
}

TEST(AsyncGrpcRuntimeTest, FailsImmediatelyWhenThreadPoolIsUnavailable) {
    core::ThreadPoolOptions pool_options;
    pool_options.worker_count = 1;
    auto pool = std::make_shared<core::ThreadPool>(std::move(pool_options));
    auto runtime = CreateRuntime(pool);
    auto handler = std::make_shared<LambdaEmotionHandler>(
        [](const auto&, const auto&, auto&) { return core::Status::Ok(); });
    server::grpc_service::AsyncEmotionGrpcService service(runtime, handler);
    GrpcServerHarness server(service);
    auto stub = multimodal_inference::MultimodalInference::NewStub(server.channel());

    grpc::ClientContext context;
    multimodal_inference::EmotionResponse response;
    const auto status = stub->PredictEmotion(&context, Request(), &response);

    EXPECT_EQ(status.error_code(), grpc::StatusCode::UNAVAILABLE);
    const auto snapshot = runtime->Snapshot();
    EXPECT_EQ(snapshot.submission_failures, 1);
    EXPECT_EQ(snapshot.inflight_calls, 0);
}

} // namespace
