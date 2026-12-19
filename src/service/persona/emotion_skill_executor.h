#pragma once

#include "../../skill/skill_executor.h"
#include "session_manager.h"

namespace agent::service::persona {

class IEmotionAnalyzer;

agent::skill::SkillManifest DefaultEmotionSkillManifest();

// 与 SkillInvocationService 共享执行 ID；会话及计算池由宿主拥有，销毁前须 Stop。
class EmotionSkillExecutor final : public agent::skill::ISkillExecutor {
public:
    EmotionSkillExecutor(SessionManager& sessions, std::shared_ptr<IEmotionAnalyzer> analyzer,
                         core::ThreadPool& compute_pool);
    ~EmotionSkillExecutor() override;
    EmotionSkillExecutor(const EmotionSkillExecutor&) = delete;
    EmotionSkillExecutor& operator=(const EmotionSkillExecutor&) = delete;

    core::Result<SkillSessionSnapshot> Start(const agent::skill::SkillExecutionRequest& request,
                                             agent::skill::SkillExecutionCallbacks callbacks) override;
    core::Status Cancel(std::string_view execution_id) override;
    void Stop() noexcept;

private:
    struct State;
    std::shared_ptr<State> state_;
    core::ThreadPool& compute_pool_;
};

}
