#include "emotion_skill_executor.h"
#include "persona_runtime.h"
#include "coroutine_awaitable.h"
#include "coroutine_task.h"

#include <nlohmann/json.hpp>

namespace agent::service::persona {

agent::skill::SkillManifest DefaultEmotionSkillManifest() {
    skill::SkillManifest manifest;
    manifest.skill_id = "persona.emotion";
    manifest.tool_name = "analyze_emotion_state";
    manifest.version = "1.0.0";
    manifest.description = "在用户出现情绪波动、异议、挫败、欣喜、犹豫或关系转折时，结合上一轮完整对话与当前话语更新连续情绪状态并返回自然回应建议；纯事实问答或平淡信息核对无需调用。";
    manifest.prompt_instruction = "仅在对话出现明显情绪变化、异议安抚或正向共鸣转折时调用；纯事务性问答直接回复，不调用此工具，也不复述分析过程。";
    manifest.input_schema_json = R"({"type":"object","properties":{"user_utterance":{"type":"string"}}})";
    manifest.output_schema_json = R"({"type":"object","properties":{"has_guidance":{"type":"boolean"},"emotion_prompt":{"type":"string"}},"required":["has_guidance","emotion_prompt"]})";
    manifest.exposure = skill::ToolExposure::Always;
    manifest.execution = skill::ToolExecution::Model;
    manifest.read_only = false;
    manifest.executor = {"native", "persona.emotion", "{}"};
    return manifest;
}

struct EmotionSkillExecutor::State {
    struct Job {
        skill::SkillExecutionRequest request;
        std::function<void(skill::SkillResult)> complete;
        std::atomic_bool cancelled{false};

        void Deliver(std::string prompt, core::Status status = core::Status::Ok()) noexcept {
            try {
                skill::SkillResult result;
                result.execution_id = request.execution_id;
                result.call_id = request.call.call_id;
                result.skill_id = "persona.emotion";
                result.status = std::move(status);
                result.result_json = nlohmann::json{{"has_guidance", !prompt.empty()},
                    {"emotion_prompt", prompt}}.dump();
                auto callback = std::move(complete);
                callback(std::move(result));
            } catch (...) {
                core::LoggerAdapter::ForModule("skill").warn("emotion result delivery failed");
            }
        }
    };

    State(SessionManager& manager, std::shared_ptr<IEmotionAnalyzer> provider)
        : sessions(manager), analyzer(std::move(provider)) {}

    std::mutex mutex;
    std::optional<std::reference_wrapper<SessionManager>> sessions;
    std::shared_ptr<IEmotionAnalyzer> analyzer;
    std::unordered_map<std::string, std::shared_ptr<Job>> active;

    // 仅在锁内借用 SessionManager；关停解除借用后，迟到的 RPC 只能释放协程帧。
    core::Result<EmotionSkillSnapshot> Read(const Job& job) {
        std::lock_guard lock(mutex);
        if (!sessions || job.cancelled) return core::Status::Error(core::ErrorCode::Cancelled);
        return sessions->get().ReadEmotionSnapshot(job.request.session_id);
    }

    core::Result<EmotionState> Commit(const Job& job, const EmotionSkillSnapshot& snapshot) {
        std::lock_guard lock(mutex);
        if (!sessions || job.cancelled) return core::Status::Error(core::ErrorCode::Cancelled);
        return sessions->get().CommitEmotionUpdate(job.request.session_id,
            snapshot.emotion_processed_turn_count, snapshot.committed_turn_count, snapshot.emotion_state);
    }

    core::Status CacheUser(const Job& job, std::string user_input, EmotionInfo emotion) {
        std::lock_guard lock(mutex);
        if (!sessions || job.cancelled) return core::Status::Error(core::ErrorCode::Cancelled);
        return sessions->get().CacheUserEmotion(job.request.session_id, std::move(user_input), std::move(emotion));
    }

    core::async::task<core::Result<EmotionAnalysis>> Analyze(const Job& job, std::string text,
        std::shared_ptr<const PersonalityConfig> personality) {
        if (job.cancelled) co_return core::Status::Error(core::ErrorCode::Cancelled);
        if (!analyzer) co_return core::Status::Error(core::ErrorCode::FailedPrecondition, "no emotion analyzer");
        if (auto async = std::dynamic_pointer_cast<IAsyncEmotionAnalyzer>(analyzer)) {
            co_return co_await core::async::CallbackAwaiter<EmotionAnalysis>([&](auto done) {
                return async->AnalyzeAsync(std::move(text), job.request.trace_id,
                                           std::move(personality), std::move(done));
            });
        }
        co_return analyzer->Analyze(text, job.request.trace_id, std::move(personality));
    }

    // Start 的完成闭包保活 State 和 Job；子协程只在父帧等待期间借用它们。
    core::async::task<core::Result<std::string>> Run(const Job& job) {
        auto read = Read(job);
        if (!read.ok()) co_return read.status();
        auto& snapshot = read.value();
        auto& tracker = snapshot.emotion_state;
        if (auto& turn = snapshot.last_committed_turn) {
            for (std::uint64_t i = 0; i < snapshot.skipped_turns; ++i) {
                if (job.cancelled) co_return core::Status::Error(core::ErrorCode::Cancelled);
                tracker.DecayTurn();
            }
            EmotionInfo u;
            if (snapshot.cached_user_emotion && snapshot.cached_user_emotion->user_input == turn->user_input) {
                u = snapshot.cached_user_emotion->emotion;
            } else {
                auto user = co_await Analyze(job, turn->user_input, snapshot.personality);
                if (!user.ok()) co_return user.status();
                u = user.value().emotion;
            }
            auto ai = co_await Analyze(job, turn->response, snapshot.personality);
            if (!ai.ok()) co_return ai.status();
            const auto& a = ai.value().emotion;
            auto update = tracker.Update(u.primary, u.intensity, a.primary, a.intensity);
            if (!update.ok()) co_return update.status();
            auto committed = Commit(job, snapshot);
            if (!committed.ok()) co_return committed.status();
            // 重叠调用以 CAS 胜者生成提示，临时视图不再采样或写回。
            tracker = EmotionStateTracker(tracker.config(), committed.value(), 0);
        }
        auto input = job.request.user_input;
        if (input.empty()) {
            auto args = nlohmann::json::parse(job.request.call.arguments_json, nullptr, false);
            if (args.is_object() && args.contains("user_utterance") && args["user_utterance"].is_string())
                input = args["user_utterance"].get<std::string>();
        }
        std::string prompt = tracker.GetPromptHint().value_or("");
        if (!input.empty()) {
            const std::string cached_input = input;
            auto current = co_await Analyze(job, std::move(input), snapshot.personality);
            if (!current.ok()) co_return current.status();
            // 缓存本轮已分析的 user_emotion，供下一轮更新状态机时直接复用，避免重复 BERT 推理。
            (void)CacheUser(job, cached_input, current.value().emotion);
            auto directive = snapshot.prompt_builder->BuildEmotionDirectives(current.value());
            if (!directive.ok()) co_return directive.status();
            if (!prompt.empty() && !directive.value().empty()) prompt += '\n';
            prompt += directive.value();
        }
        co_return prompt;
    }

    void Finish(const std::shared_ptr<Job>& job, core::Result<std::string> result) {
        {
            std::lock_guard lock(mutex);
            if (job->cancelled) return;
            active.erase(job->request.execution_id);
        }
        if (!result.ok()) {
            core::LoggerAdapter::ForModule("skill").warn("[trace={}] emotion guidance unavailable: {}",
                job->request.trace_id, result.status().message());
            job->Deliver({});
        } else {
            job->Deliver(std::move(result).value());
        }
    }
};

EmotionSkillExecutor::EmotionSkillExecutor(SessionManager& sessions, std::shared_ptr<IEmotionAnalyzer> analyzer,
                                         core::ThreadPool& compute_pool)
    : state_(std::make_shared<State>(sessions, std::move(analyzer))), compute_pool_(compute_pool) {}

EmotionSkillExecutor::~EmotionSkillExecutor() { Stop(); }

core::Result<SkillSessionSnapshot> EmotionSkillExecutor::Start(const skill::SkillExecutionRequest& request,
    skill::SkillExecutionCallbacks callbacks) {
    if (!callbacks.on_result || request.execution_id.empty() || request.session_id.empty())
        return core::Status::Error(core::ErrorCode::InvalidArgument, "missing emotion execution identity or callback");
    auto state = state_;
    auto job = std::make_shared<State::Job>();
    job->request = request;
    job->complete = std::move(callbacks.on_result);
    {
        std::lock_guard lock(state->mutex);
        if (!state->sessions) return core::Status::Error(core::ErrorCode::Cancelled, "emotion executor stopped");
        if (!state->active.emplace(request.execution_id, job).second)
            return core::Status::Error(core::ErrorCode::AlreadyExists, "duplicate emotion execution");
        // 即便只有同步分析器，也不在调用线程执行推理。
        auto status = compute_pool_.Submit([state, job] {
            state->Run(*job).Start([state, job](core::Result<core::Result<std::string>> result) {
                if (!result.ok()) state->Finish(job, result.status());
                else state->Finish(job, std::move(result).value());
            });
        }, {}, "emotion-skill");
        if (!status.ok()) {
            state->active.erase(request.execution_id);
            return status;
        }
    }
    SkillSessionSnapshot snapshot;
    snapshot.execution_id = request.execution_id;
    snapshot.skill_id = "persona.emotion";
    snapshot.session_id = request.session_id;
    snapshot.user_uuid = request.user_uuid;
    snapshot.persona_id = request.persona_id;
    snapshot.trace_id = request.trace_id;
    snapshot.state = SkillSessionState::Running;
    return snapshot;
}

core::Status EmotionSkillExecutor::Cancel(std::string_view execution_id) {
    std::shared_ptr<State::Job> job;
    {
        std::lock_guard lock(state_->mutex);
        auto node = state_->active.extract(std::string(execution_id));
        if (node.empty()) return core::Status::Ok();
        job = std::move(node.mapped());
        job->cancelled = true;
    }
    job->Deliver({}, core::Status::Error(core::ErrorCode::Cancelled, "emotion execution cancelled"));
    return core::Status::Ok();
}

void EmotionSkillExecutor::Stop() noexcept {
    decltype(state_->active) pending;
    {
        std::lock_guard lock(state_->mutex);
        state_->sessions.reset();
        pending.swap(state_->active);
        for (auto& [_, job] : pending) job->cancelled = true;
    }
    for (auto& [_, job] : pending)
        job->Deliver({}, core::Status::Error(core::ErrorCode::Cancelled, "emotion executor stopped"));
}

}
