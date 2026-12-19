#pragma once
#include "persona_runtime.h"
#include "gateway_session_affinity_scheduler.h"
#include <gtest/gtest.h>
#include <condition_variable>
#include <mutex>

// 运行时与情绪工具测试共享可手动完成的 provider，精确控制异步交错。
namespace {
using agent::llm::ChatCompletionRequest;
using agent::llm::ChatCompletionResponse;
using agent::llm::ChatMessage;
using agent::semantic_cache::CacheLookupRequest;
using agent::semantic_cache::CacheLookupResult;
using agent::semantic_cache::CacheStoreRequest;
using agent::service::persona::ChatRequest;
using agent::service::persona::ChatResponse;
using agent::service::persona::CreateSessionRequest;
using agent::service::persona::EmotionAnalysis;
using agent::service::persona::EmotionCalibrationSample;
using agent::service::persona::GatewaySessionAffinityScheduler;
using agent::service::persona::GatewaySessionAffinitySchedulerOptions;
using agent::service::persona::GenerationParams;
using agent::service::persona::NeutralEmotionAnalyzer;
using agent::service::persona::PersonaRuntime;
using agent::service::persona::PersonaRuntimeOptions;
using agent::service::persona::PersonalityConfig;
using agent::service::persona::SemanticMemoryContextProvider;
using agent::service::persona::SessionManager;
using agent::service::persona::SkillObservation;
using agent::service::persona::SkillSessionManager;
using agent::service::persona::SkillSessionOptions;
using agent::service::persona::SkillSessionStartRequest;
using agent::service::persona::SkillSessionState;
using agent::service::persona::SkillSessionStopRequest;
using agent::service::persona::ToolMemoryContext;
using agent::service::persona::ToolMemoryHit;
using agent::service::persona::ToolMemoryQuery;

class FakeSemanticCache final : public agent::semantic_cache::ISemanticCache {
public:
    core::Result<CacheLookupResult> Lookup(const CacheLookupRequest& req) override {
        std::lock_guard lock(mutex_);
        last_lookup = req;
        CacheLookupResult result;
        result.hit = lookup_hit;
        result.payload = lookup_payload;
        result.similarity_score = 0.97f;
        return result;
    }

    core::Status Store(const CacheStoreRequest& req) override {
        std::lock_guard lock(mutex_);
        stores.push_back(req);
        return core::Status::Ok();
    }

    bool lookup_hit = true;
    std::string lookup_payload = "历史筛选上下文";
    CacheLookupRequest last_lookup;
    std::vector<CacheStoreRequest> stores;
    std::mutex mutex_;
};

class FakeLlmClient final : public agent::llm::ILlmClient {
public:
    core::Result<ChatCompletionResponse> Complete(const ChatCompletionRequest& req) override {
        std::lock_guard lock(mutex_);
        last_request = req;
        ChatCompletionResponse response;
        if (tool_round_trip && call_count++ == 0) {
            response.tool_calls.push_back({"persona-call-1", "vision.observe", R"({"reason":"look"})"});
        } else {
            response.content = tool_round_trip ? "工具结果后的最终回复" : "这是回复";
        }
        response.prompt_tokens = 30;
        response.completion_tokens = 12;
        response.total_tokens = 42;
        return response;
    }

    bool tool_round_trip = false;
    int call_count = 0;
    ChatCompletionRequest last_request;
    std::mutex mutex_;
};

class ManualAsyncLlmClient final : public agent::llm::IAsyncLlmClient {
private:
    struct Pending;

    class Operation final : public agent::llm::IAsyncLlmOperation {
    public:
        explicit Operation(std::weak_ptr<Pending> pending)
            : pending_(std::move(pending)) {}

        void Cancel() noexcept override;

    private:
        std::weak_ptr<Pending> pending_;
    };

    struct Pending {
        ChatCompletionRequest request;
        Callback callback;
        std::atomic<bool> completed{false};

        void Finish(core::Result<ChatCompletionResponse> result) noexcept {
            if (completed.exchange(true, std::memory_order_acq_rel)) {
                return;
            }
            callback(std::move(result));
        }
    };

public:
    core::Result<std::shared_ptr<agent::llm::IAsyncLlmOperation>> CompleteAsync(
        ChatCompletionRequest request,
        Callback callback) override {
        auto pending = std::make_shared<Pending>();
        pending->request = std::move(request);
        pending->callback = std::move(callback);
        {
            std::lock_guard lock(mutex_);
            pending_.push_back(pending);
        }
        condition_.notify_all();
        if (before_return) before_return(Count());
        if (immediate_first_tool && Count() == 1) {
            ChatCompletionResponse response;
            response.tool_calls.push_back({"immediate-call", "vision_observe", "{}"});
            pending->Finish(std::move(response));
        }
        return std::shared_ptr<agent::llm::IAsyncLlmOperation>(
            std::make_shared<Operation>(pending));
    }

    bool WaitForCount(std::size_t count, std::chrono::milliseconds timeout) {
        std::unique_lock lock(mutex_);
        return condition_.wait_for(lock, timeout, [&] { return pending_.size() >= count; });
    }

    void Complete(std::size_t index, std::string content) {
        std::shared_ptr<Pending> pending;
        {
            std::lock_guard lock(mutex_);
            ASSERT_LT(index, pending_.size());
            pending = pending_[index];
        }
        ChatCompletionResponse response;
        response.content = std::move(content);
        response.model = "async-test-model";
        response.prompt_tokens = 11;
        response.completion_tokens = 7;
        response.total_tokens = 18;
        pending->Finish(std::move(response));
    }

    void CompleteWithToolCall(std::size_t index,
                              std::string id,
                              std::string name,
                              std::string arguments) {
        std::shared_ptr<Pending> pending;
        {
            std::lock_guard lock(mutex_);
            ASSERT_LT(index, pending_.size());
            pending = pending_[index];
        }
        ChatCompletionResponse response;
        response.model = "async-test-model";
        response.prompt_tokens = 23;
        response.completion_tokens = 5;
        response.total_tokens = 28;
        response.tool_calls.push_back({std::move(id), std::move(name), std::move(arguments)});
        pending->Finish(std::move(response));
    }

    ChatCompletionRequest RequestAt(std::size_t index) const {
        std::lock_guard lock(mutex_);
        return pending_.at(index)->request;
    }

    std::size_t Count() const {
        std::lock_guard lock(mutex_);
        return pending_.size();
    }

    std::function<void(std::size_t)> before_return;
    bool immediate_first_tool = false;

private:
    mutable std::mutex mutex_;
    std::condition_variable condition_;
    std::vector<std::shared_ptr<Pending>> pending_;
};

void ManualAsyncLlmClient::Operation::Cancel() noexcept {
    if (auto pending = pending_.lock()) {
        pending->Finish(core::Status::Error(core::ErrorCode::Cancelled,
                                            "manual async LLM operation cancelled"));
    }
}

class FixedEmotionAnalyzer final : public agent::service::persona::IEmotionAnalyzer {
public:
    explicit FixedEmotionAnalyzer(EmotionAnalysis analysis)
        : analysis_(std::move(analysis)) {}

    core::Result<EmotionAnalysis> Analyze(std::string_view,
                                          std::string_view,
                                          std::shared_ptr<const PersonalityConfig> = nullptr) override {
        ++calls;
        return analysis_;
    }
    std::atomic_int calls{0};

private:
    EmotionAnalysis analysis_;
};

class ManualAsyncEmotionAnalyzer final
    : public agent::service::persona::IEmotionAnalyzer,
      public agent::service::persona::IAsyncEmotionAnalyzer {
public:
    core::Result<EmotionAnalysis> Analyze(
        std::string_view,
        std::string_view,
        std::shared_ptr<const PersonalityConfig> = nullptr) override {
        return core::Status::Error(core::ErrorCode::InternalError,
                                   "unexpected synchronous emotion analysis");
    }

    core::Status AnalyzeAsync(
        std::string text,
        std::string trace_id,
        std::shared_ptr<const PersonalityConfig>,
        AnalyzeCompletion completion) override {
        {
            std::lock_guard lock(mutex_);
            texts_.push_back(std::move(text));
            trace_ids_.push_back(std::move(trace_id));
            completions_.push_back(std::move(completion));
        }
        condition_.notify_all();
        return core::Status::Ok();
    }

    bool WaitForCount(std::size_t count) {
        std::unique_lock lock(mutex_);
        return condition_.wait_for(lock, std::chrono::seconds(2), [&] {
            return completions_.size() >= count;
        });
    }

    std::vector<std::string> Texts() {
        std::lock_guard lock(mutex_);
        return texts_;
    }

    void Complete(std::size_t index, core::Result<EmotionAnalysis> emotion) {
        AnalyzeCompletion completion;
        {
            std::lock_guard lock(mutex_);
            completion = std::move(completions_.at(index));
        }
        completion(std::move(emotion));
    }

private:
    std::mutex mutex_;
    std::condition_variable condition_;
    std::vector<std::string> texts_;
    std::vector<std::string> trace_ids_;
    std::vector<AnalyzeCompletion> completions_;
};

CreateSessionRequest MakeSessionRequest() {
    PersonalityConfig personality;
    personality.name = "小橘";
    personality.description = "教育陪伴人格";

    CreateSessionRequest req;
    req.user_uuid = "user-runtime";
    req.persona_id = "persona-main";
    req.session_id = "session-runtime";
    req.trace_id = "trace-create";
    req.personality = std::move(personality);
    req.time_awareness = false;
    req.emotion_state_config.noise_sigma = 0.0;
    return req;
}

EmotionAnalysis MakeEmotion(std::string primary, double intensity) {
    EmotionAnalysis analysis;
    analysis.emotion.primary = std::move(primary);
    analysis.emotion.intensity = intensity;
    analysis.emotion.primary_prob = 1.0;
    analysis.emotion.probabilities = {{analysis.emotion.primary, 1.0}};
    analysis.behavior = "unknown";
    analysis.tone = "neutral";
    return analysis;
}

}
