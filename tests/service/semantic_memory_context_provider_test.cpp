#include "persona_runtime.h"
#include "gateway_session_affinity_scheduler.h"
#include "l0_memory_cache_adapter.h"
#include "../../src/storage/vector/sqlite_vector_repository.h"
#include <filesystem>
#include <fstream>

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>
#include <future>
#include <thread>

namespace {

using agent::semantic_cache::CacheLookupRequest;
using agent::semantic_cache::CacheLookupResult;
using agent::semantic_cache::CacheStoreRequest;
using agent::service::persona::AsyncMemoryContextRequest;
using agent::service::persona::ConversationTurn;
using agent::service::persona::RecalledContext;
using agent::service::persona::SemanticMemoryContextProvider;

class CountingEmbedding final : public vector::IEmbeddingModel {
public:
    mutable std::atomic<std::size_t> rows{0};
    std::size_t Dimension() const noexcept override { return agent::semantic_cache::kExpectedEmbeddingDim; }
    vector::PoolingStrategy Pooling() const noexcept override { return vector::PoolingStrategy::Mean; }
    bool Normalized() const noexcept override { return true; }
    core::Result<vector::EmbeddingBatch> Embed(const vector::TokenizedBatch& batch) const override {
        rows += batch.batch_size;
        std::vector<float> values(batch.batch_size * Dimension());
        for (std::size_t i = 0; i < batch.batch_size; ++i) values[i * Dimension()] = 1;
        return vector::EmbeddingBatch{batch.batch_size, Dimension(), std::move(values)};
    }
};

class TurnTestLlm final : public agent::llm::ILlmClient, public agent::llm::IAsyncLlmClient {
    struct Operation final : agent::llm::IAsyncLlmOperation {
        void Cancel() noexcept override {}
    };
public:
    core::Result<agent::llm::ChatCompletionResponse> Complete(const agent::llm::ChatCompletionRequest&) override {
        agent::llm::ChatCompletionResponse response;
        response.content = "answer";
        return response;
    }
    core::Result<std::shared_ptr<agent::llm::IAsyncLlmOperation>> CompleteAsync(
        agent::llm::ChatCompletionRequest request, Callback callback) override {
        callback(Complete(request));
        return std::shared_ptr<agent::llm::IAsyncLlmOperation>(std::make_shared<Operation>());
    }
};

TEST(SemanticMemoryContextProviderTest, AsyncTurnEncodesOnceAcrossL0L3L4AndAdmission) {
    using namespace agent::service::persona;
    using namespace agent::semantic_cache;
    auto redis = std::make_shared<RedisConnectionPool>(RedisPoolOptions{.port = "5000"});
    if (auto status = redis->Start(); !status.ok()) GTEST_SKIP() << status.message();
    const auto id = "turn-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    const auto path = std::filesystem::temp_directory_path() / id;
    const auto tokenizer_path = path.string() + ".json";
    // 最小词表仍走真实分词器，计数以模型实际处理的行数为准。
    std::ofstream(tokenizer_path, std::ios::binary)
        << R"({"version":"1.0","model":{"type":"WordLevel","vocab":{"[UNK]":0,"query":1},"unk_token":"[UNK]"}})";
    auto tokenizer = vector::HfTokenizer::LoadFromFile(tokenizer_path);
    std::filesystem::remove(tokenizer_path);
    ASSERT_TRUE(tokenizer.ok()) << tokenizer.status().message();
    auto model = std::make_shared<CountingEmbedding>();
    auto pipeline = std::make_shared<vector::EmbeddingPipeline>(
        std::make_shared<vector::HfTokenizer>(std::move(tokenizer).value()), model);
    auto pool = std::make_shared<storage::sqlite::SqliteConnectionPool>(
        storage::sqlite::SqliteConnectionPoolOptions{.path = path.string()});
    ASSERT_TRUE(pool->Start().ok());
    auto repo = std::make_shared<agent::vector_storage::SqliteVectorRepository>(pool);
    ASSERT_TRUE(repo->EnsureSchema().ok());
    auto collection = repo->EnsureCollection({"turn", "model", "tokens", "mean", "l2", model->Dimension(), "1", "1"});
    ASSERT_TRUE(collection.ok()) << collection.status().message();
    auto partitions = std::make_shared<agent::vector_storage::PartitionRegistry>(repo);
    auto index = std::make_shared<agent::vector::VectorIndexManager>(
        repo, partitions, model->Dimension(), agent::vector::IndexManagerOptions{});
    for (bool fact : {true, false}) {
        auto partition = partitions->Resolve({collection.value(), fact ? "default" : "", fact ? id : "", fact ? "L3" : "L4"});
        ASSERT_TRUE(partition.ok());
        agent::vector_storage::EntryRecord entry;
        entry.partition_id = partition.value();
        entry.cache_key = entry.memory_hash = fact ? "fact" : "tool";
        entry.memory_type = fact ? "fact" : "capability";
        entry.payload = fact ? "remember this" : "tool instruction";
        entry.vector.resize(model->Dimension());
        entry.vector.front() = 1;
        auto inserted = repo->InsertEntry(std::move(entry));
        ASSERT_TRUE(inserted.ok()) << inserted.status().message();
    }
    auto llm = std::make_shared<TurnTestLlm>();
    agent::memory::LongTermMemoryCompressorOptions options;
    options.redis_pool = redis;
    options.llm_client = llm;
    options.vector_repo = repo;
    options.partition_registry = partitions;
    options.index_manager = index;
    options.embedding_pipeline = pipeline;
    options.collection_id = collection.value();
    auto compressor = agent::memory::LongTermMemoryCompressor::Create(std::move(options));
    ASSERT_TRUE(compressor.ok()) << compressor.status().message();
    std::shared_ptr<agent::memory::LongTermMemoryCompressor> l3 = std::move(compressor).value();
    auto empty = l3->SearchFacts({"default", "empty"}, "query");
    ASSERT_TRUE(empty.ok() && empty.value().empty());
    EXPECT_EQ(model->rows.load(), 0u);

    core::ThreadPool compute({1, 32, "turn-compute"});
    core::ThreadPool io({1, 32, "turn-io", std::make_shared<GatewaySessionAffinityScheduler>()});
    core::ThreadPool calls({1, 32, "turn-llm", std::make_shared<GatewaySessionAffinityScheduler>()});
    ASSERT_TRUE(compute.Start().ok() && io.Start().ok() && calls.Start().ok());
    auto metadata = std::make_shared<SqliteL0SessionBatchMetadataStore>(pool);
    auto cache = std::make_shared<L0MemoryCacheAdapter>(pipeline, redis, metadata, 100);
    ASSERT_TRUE(cache->ConfigureBatching(compute, io).ok());
    ASSERT_TRUE(cache->StartBatching().ok());
    auto memory = std::make_shared<SemanticMemoryContextProvider>(cache, l3);
    memory->ConfigureBlockingPool(io);
    auto tools = std::make_shared<VectorToolMemoryProvider>(pipeline, index, partitions,
        VectorToolMemoryProviderOptions{.collection_id = collection.value()});
    ASSERT_TRUE(tools->ConfigureAsync(compute, io).ok());
    ASSERT_TRUE(tools->StartAsync().ok());
    SessionManager sessions(compute, io, {}, core::LoggerAdapter::ForModule("service"), &calls);
    CreateSessionRequest session;
    session.user_uuid = session.session_id = id;
    session.persona_id = "persona";
    session.personality.name = "test";
    session.personality.description = "test persona";
    ASSERT_TRUE(sessions.CreateSession(std::move(session)).ok());
    PersonaRuntime runtime(sessions, memory, std::make_shared<NeutralEmotionAnalyzer>(), llm,
        PersonaRuntimeOptions{.default_model = "test"}, nullptr, tools, nullptr,
        core::LoggerAdapter::ForModule("service"), nullptr, llm);
    auto done = std::make_shared<std::promise<core::Result<ChatResponse>>>();
    auto future = done->get_future();
    ASSERT_TRUE(runtime.SubmitChat({id, "query", "trace"},
        [done](auto result) { done->set_value(std::move(result)); }).ok());
    ASSERT_EQ(future.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    auto result = future.get();
    ASSERT_TRUE(result.ok()) << result.status().message();
    EXPECT_TRUE(result.value().l3_hit);
    EXPECT_TRUE(result.value().l4_hit);
    EXPECT_EQ(model->rows.load(), 1u);
    auto keys = redis->Scan(BuildL0BatchScanPattern({"default", id, id}));
    ASSERT_EQ(keys.value().size(), 1u);
    EXPECT_EQ(redis->HGetAll(keys.value().front()).value().size(), 1u);

    using State = vector::TurnEmbeddingContext;
    auto state = std::make_shared<State>();
    state->Publish(pipeline, "answer", {2.f}, State::Slot::AgentResponse);
    state->Publish(pipeline, "query", {1.f});
    EXPECT_FALSE(state->Find(pipeline, "answer"));
    EXPECT_FALSE(state->Find(std::make_shared<vector::EmbeddingPipeline>(*pipeline), "query"));
    ToolMemoryQuery changed{id, id, "persona", "trace", "changed", state};
    ASSERT_TRUE(tools->Query(changed).ok());
    EXPECT_EQ(model->rows.load(), 2u);
    EXPECT_TRUE(state->Find(pipeline, "changed"));
    auto reply = state->Find(pipeline, "answer", State::Slot::AgentResponse);
    ASSERT_TRUE(reply);
    EXPECT_EQ(reply->front(), 2.f);
    sessions.CloseSession(id);
    tools->ShutdownAsync();
    cache->ShutdownBatching();
    calls.Shutdown(true);
    io.Shutdown(true);
    compute.Shutdown(true);
    EXPECT_TRUE(redis->Del(keys.value()).ok());
    pool->Close();
    std::filesystem::remove(path);
}

class ManualAsyncSemanticCache final
    : public agent::semantic_cache::ISemanticCache,
      public agent::semantic_cache::IAsyncSemanticCache {
public:
    core::Result<CacheLookupResult> Lookup(const CacheLookupRequest&) override {
        return core::Status::Error(core::ErrorCode::InternalError,
                                   "unexpected synchronous lookup");
    }

    core::Status Store(const CacheStoreRequest&) override {
        return core::Status::Ok();
    }

    core::Status LookupAsync(CacheLookupRequest request,
                             LookupCompletion completion) override {
        if (complete_synchronously) {
            CacheLookupResult result;
            result.hit = true;
            result.payload = "sync-memory";
            completion(std::move(result));
            if (complete_twice) {
                CacheLookupResult duplicate;
                duplicate.hit = true;
                duplicate.payload = "duplicate-memory";
                completion(std::move(duplicate));
            }
            return start_status;
        }
        if (!start_status.ok()) {
            return start_status;
        }
        {
            std::lock_guard lock(mutex_);
            requests_.push_back(std::move(request));
            completions_.push_back(std::move(completion));
        }
        condition_.notify_all();
        return core::Status::Ok();
    }

    bool WaitForCount(std::size_t count) const {
        std::unique_lock lock(mutex_);
        return condition_.wait_for(lock, std::chrono::seconds(2), [&] {
            return requests_.size() >= count;
        });
    }

    CacheLookupRequest Request(std::size_t index) const {
        std::lock_guard lock(mutex_);
        return requests_.at(index);
    }

    void Complete(std::size_t index, core::Result<CacheLookupResult> result) {
        LookupCompletion completion;
        {
            std::lock_guard lock(mutex_);
            completion = completions_.at(index);
        }
        completion(std::move(result));
    }

    core::Status start_status = core::Status::Ok();
    bool complete_synchronously = false;
    bool complete_twice = false;

private:
    mutable std::mutex mutex_;
    mutable std::condition_variable condition_;
    std::vector<CacheLookupRequest> requests_;
    std::vector<LookupCompletion> completions_;
};

AsyncMemoryContextRequest MakeRequest() {
    AsyncMemoryContextRequest request;
    request.session_id = "session-a";
    request.tenant_id = "tenant-a";
    request.user_uuid = "user-a";
    request.persona_id = "persona-a";
    request.query = "当前问题";
    request.trace_id = "trace-a";
    request.max_recent_turns = 2;
    request.current_session_recent = {
        ConversationTurn{.user_input = "u1", .response = "a1"},
        ConversationTurn{.user_input = "u2", .response = "a2", .turn_id = "session-a:2"},
        ConversationTurn{.user_input = "u3", .response = "a3", .turn_id = "session-a:3"},
    };
    return request;
}

TEST(SemanticMemoryContextProviderTest, PreservesScopeAndCompletesAcceptedLookupOnce) {
    auto cache = std::make_shared<ManualAsyncSemanticCache>();
    SemanticMemoryContextProvider provider(cache);

    std::mutex mutex;
    std::optional<RecalledContext> observed;
    std::atomic<int> callback_count{0};
    auto status = provider.BuildContextAsync(
        MakeRequest(),
        [&](core::Result<RecalledContext> result) {
            callback_count.fetch_add(1, std::memory_order_relaxed);
            ASSERT_TRUE(result.ok()) << result.status().message();
            std::lock_guard lock(mutex);
            observed = std::move(result).value();
        });

    ASSERT_TRUE(status.ok()) << status.message();
    ASSERT_TRUE(cache->WaitForCount(1));
    const auto lookup = cache->Request(0);
    EXPECT_EQ(lookup.session_id, "session-a");
    EXPECT_EQ(lookup.tenant_id, "tenant-a");
    EXPECT_EQ(lookup.user_id, "user-a");
    EXPECT_EQ(lookup.persona_id, "persona-a");
    EXPECT_EQ(lookup.extra.at("trace_id"), "trace-a");
    ASSERT_EQ(lookup.recent_turns.size(), 2u);
    EXPECT_EQ(lookup.recent_turn_ids, (std::vector<std::string>{"session-a:2", "session-a:3"}));
    EXPECT_NE(lookup.recent_turns[0].find("u2"), std::string::npos);
    EXPECT_NE(lookup.recent_turns[1].find("u3"), std::string::npos);

    CacheLookupResult hit;
    hit.hit = true;
    hit.payload = "tenant-a-user-a-memory";
    cache->Complete(0, std::move(hit));
    CacheLookupResult duplicate;
    duplicate.hit = true;
    duplicate.payload = "must-not-replace";
    cache->Complete(0, std::move(duplicate));

    EXPECT_EQ(callback_count.load(std::memory_order_relaxed), 1);
    std::lock_guard lock(mutex);
    ASSERT_TRUE(observed.has_value());
    EXPECT_TRUE(observed->l0_hit);
    EXPECT_EQ(observed->recent_turns.size(), 2u);
    EXPECT_NE(observed->system_context.find("tenant-a-user-a-memory"), std::string::npos);
    EXPECT_EQ(observed->system_context.find("must-not-replace"), std::string::npos);
}

TEST(SemanticMemoryContextProviderTest, DispatchesContinuationOffInlineL0Callback) {
    auto cache = std::make_shared<ManualAsyncSemanticCache>();
    cache->complete_synchronously = true;
    core::ThreadPool io({1, 8, "memory-context-test"});
    ASSERT_TRUE(io.Start().ok());
    SemanticMemoryContextProvider provider(cache);
    provider.ConfigureBlockingPool(io);
    std::promise<std::thread::id> done;
    auto future = done.get_future();
    ASSERT_TRUE(provider.BuildContextAsync(MakeRequest(), [&](auto result) {
        EXPECT_TRUE(result.ok());
        done.set_value(std::this_thread::get_id());
    }).ok());
    ASSERT_EQ(future.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    EXPECT_NE(future.get(), std::this_thread::get_id());
    io.Shutdown(true);
}

TEST(SemanticMemoryContextProviderTest, ReturnsStartFailureWithoutCompletion) {
    auto cache = std::make_shared<ManualAsyncSemanticCache>();
    cache->start_status = core::Status::Error(
        core::ErrorCode::ResourceExhausted,
        "batch queue full");
    SemanticMemoryContextProvider provider(cache);
    std::atomic<int> callback_count{0};

    auto status = provider.BuildContextAsync(
        MakeRequest(),
        [&](core::Result<RecalledContext>) {
            callback_count.fetch_add(1, std::memory_order_relaxed);
        });

    EXPECT_FALSE(status.ok());
    EXPECT_EQ(status.code(), core::ErrorCode::ResourceExhausted);
    EXPECT_EQ(callback_count.load(std::memory_order_relaxed), 0);
}

TEST(SemanticMemoryContextProviderTest, DeliversLookupFailureExactlyOnce) {
    auto cache = std::make_shared<ManualAsyncSemanticCache>();
    SemanticMemoryContextProvider provider(cache);
    std::atomic<int> callback_count{0};
    core::ErrorCode observed = core::ErrorCode::Ok;

    ASSERT_TRUE(provider.BuildContextAsync(
        MakeRequest(),
        [&](core::Result<RecalledContext> result) {
            callback_count.fetch_add(1, std::memory_order_relaxed);
            ASSERT_FALSE(result.ok());
            observed = result.status().code();
        }).ok());
    ASSERT_TRUE(cache->WaitForCount(1));
    cache->Complete(0, core::Status::Error(core::ErrorCode::Unavailable, "model unavailable"));
    cache->Complete(0, core::Status::Error(core::ErrorCode::InternalError, "duplicate"));

    EXPECT_EQ(callback_count.load(std::memory_order_relaxed), 1);
    EXPECT_EQ(observed, core::ErrorCode::Unavailable);
}

TEST(SemanticMemoryContextProviderTest, PrefersSynchronousCompletionOverInvalidErrorReturn) {
    auto cache = std::make_shared<ManualAsyncSemanticCache>();
    cache->complete_synchronously = true;
    cache->complete_twice = true;
    cache->start_status = core::Status::Error(
        core::ErrorCode::InternalError,
        "invalid provider behavior after callback");
    SemanticMemoryContextProvider provider(cache);
    std::atomic<int> callback_count{0};
    std::string context;

    const auto status = provider.BuildContextAsync(
        MakeRequest(),
        [&](core::Result<RecalledContext> result) {
            callback_count.fetch_add(1, std::memory_order_relaxed);
            ASSERT_TRUE(result.ok()) << result.status().message();
            context = std::move(result).value().system_context;
        });

    EXPECT_TRUE(status.ok()) << status.message();
    EXPECT_EQ(callback_count.load(std::memory_order_relaxed), 1);
    EXPECT_NE(context.find("sync-memory"), std::string::npos);
    EXPECT_EQ(context.find("duplicate-memory"), std::string::npos);
}

}
