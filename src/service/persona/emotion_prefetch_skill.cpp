#include "emotion_prefetch_skill.h"
#include "coroutine_task.h"
#include "coroutine_awaitable.h"
#include <algorithm>

namespace agent::service::persona {
namespace {
core::async::task<core::Result<EmotionAnalysis>> Analyze(
    std::shared_ptr<IAsyncEmotionAnalyzer> analyzer, std::string text, std::string trace,
    std::shared_ptr<const PersonalityConfig> personality) {
    // 兼容同步完成、异步回调以及提交失败，协程帧保活 provider。
    co_return co_await core::async::CallbackAwaiter<EmotionAnalysis>([&](auto done) {
        return analyzer->AnalyzeAsync(std::move(text), std::move(trace), std::move(personality), std::move(done));
    });
}
}

EmotionPrefetchSkill::EmotionPrefetchSkill(std::shared_ptr<IEmotionAnalyzer> analyzer, EmotionPrefetchOptions options)
    : analyzer_(std::move(analyzer)), async_(std::dynamic_pointer_cast<IAsyncEmotionAnalyzer>(analyzer_)),
      options_(std::move(options)) {}

bool EmotionPrefetchSkill::Accept(std::string_view text, const EmotionState& state) const {
    if (options_.policy) return options_.policy->ShouldPrefetch(text, state);
    // 冷却周期按启用情绪的已提交轮次计算；关闭的轮次不消耗周期。
    if (state.turn_count && options_.cooldown_turns &&
        (options_.cooldown_turns >= static_cast<std::size_t>(state.turn_count) ||
         state.turn_count % (options_.cooldown_turns + 1))) return false;
    return options_.keywords.empty() || std::any_of(options_.keywords.begin(), options_.keywords.end(),
        [text](const auto& keyword) { return !keyword.empty() && text.find(keyword) != text.npos; });
}

core::Result<EmotionAnalysis> EmotionPrefetchSkill::Run(std::string_view text, std::string_view trace,
    std::shared_ptr<const PersonalityConfig> personality) const {
    return analyzer_->Analyze(text, trace, std::move(personality));
}

core::Status EmotionPrefetchSkill::RunAsync(std::string text, std::string trace,
    std::shared_ptr<const PersonalityConfig> personality, IAsyncEmotionAnalyzer::AnalyzeCompletion completion) const {
    if (!async_) {
        completion(Run(text, trace, std::move(personality)));
    } else {
        Analyze(async_, std::move(text), std::move(trace), std::move(personality)).Start(
            [completion = std::move(completion)](core::Result<core::Result<EmotionAnalysis>> result) {
                if (result.ok()) completion(std::move(result).value());
                else completion(result.status());
            });
    }
    return core::Status::Ok();
}

PostTurnEmotion EmotionPrefetchSkill::Post(std::string text, std::string trace,
    std::shared_ptr<const PersonalityConfig> personality) {
    return [self = shared_from_this(), text = std::move(text), trace = std::move(trace),
            personality = std::move(personality)](core::ThreadPool& pool, EmotionEvidenceSink sink) mutable {
        // 名额覆盖排队及 RPC 在途期；拒绝、丢弃或异常退出也经 RAII 释放。
        if (self->stopped_) return;
        if (self->pending_.fetch_add(1) >= self->options_.max_pending) {
            --self->pending_;
            return;
        }
        struct Permit {
            std::shared_ptr<EmotionPrefetchSkill> owner;
            ~Permit() { --owner->pending_; }
        };
        auto permit = std::make_shared<Permit>(self);
        auto status = pool.Submit([permit, text = std::move(text), trace = std::move(trace),
                                   personality = std::move(personality), sink = std::move(sink)]() mutable {
            if (permit->owner->stopped_) return;
            permit->owner->RunAsync(std::move(text), std::move(trace), std::move(personality),
                [permit, sink = std::move(sink)](core::Result<EmotionAnalysis> result) {
                    if (!permit->owner->stopped_ && result.ok()) sink(result.value().emotion);
                    if (!result.ok()) core::LoggerAdapter::ForModule("emotion-prefetch").warn(
                        "post-turn analysis skipped: {}", result.status().message());
                });
        });
        if (!status.ok()) core::LoggerAdapter::ForModule("emotion-prefetch").warn(
            "post-turn dispatch skipped: {}", status.message());
    };
}
}
