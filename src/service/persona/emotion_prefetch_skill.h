#pragma once
#include "persona_runtime.h"

namespace agent::service::persona {

// 确定性内部 Skill，不生成工具声明、tool_call 或模型轮次。
class EmotionPrefetchSkill final : public std::enable_shared_from_this<EmotionPrefetchSkill> {
public:
    EmotionPrefetchSkill(std::shared_ptr<IEmotionAnalyzer> analyzer, EmotionPrefetchOptions options);
    bool Accept(std::string_view text, const EmotionState& state) const;
    core::Result<EmotionAnalysis> Run(std::string_view text, std::string_view trace,
                                    std::shared_ptr<const PersonalityConfig> personality) const;
    core::Status RunAsync(std::string text, std::string trace,
                          std::shared_ptr<const PersonalityConfig> personality,
                          IAsyncEmotionAnalyzer::AnalyzeCompletion completion) const;
    PostTurnEmotion Post(std::string text, std::string trace,
                         std::shared_ptr<const PersonalityConfig> personality);
    void Stop() noexcept { stopped_ = true; }
private:
    std::shared_ptr<IEmotionAnalyzer> analyzer_;
    std::shared_ptr<IAsyncEmotionAnalyzer> async_;
    EmotionPrefetchOptions options_;
    std::atomic_size_t pending_{0};
    std::atomic_bool stopped_{false};
};
}
