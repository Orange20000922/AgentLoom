#include "emotion_skill_executor.h"
#include "persona_runtime_test_support.h"
#include <cmath>
#include <future>
#include <nlohmann/json.hpp>

namespace {
TEST(PersonaRuntimeTest, AlwaysEmotionPairsPreviousTurnAndPreservesLiveStateAtAsyncCommit) {
    using namespace agent::service::persona;
    using namespace std::chrono_literals;
    core::ThreadPool compute({1, 32, "emotion-compute"});
    core::ThreadPool io({1, 32, "emotion-io", std::make_shared<GatewaySessionAffinityScheduler>()});
    ASSERT_TRUE(compute.Start().ok());
    ASSERT_TRUE(io.Start().ok());
    SessionManager sessions(compute, io);
    auto create = MakeSessionRequest();
    create.emotion_state_config.beta = 0.35;
    create.emotion_prompt_config.emplace().emotion_map["joy"] = "自然回应喜悦";
    ASSERT_TRUE(sessions.CreateSession(create).ok());
    auto analyzer = std::make_shared<ManualAsyncEmotionAnalyzer>();
    auto registry = std::make_shared<agent::skill::InMemorySkillRegistry>();
    auto manifest = DefaultEmotionSkillManifest();
    ASSERT_TRUE(registry->Register(manifest).ok());
    auto executor = std::make_shared<EmotionSkillExecutor>(sessions, analyzer, compute);
    auto factory = std::make_shared<agent::skill::InMemorySkillExecutorFactory>();
    ASSERT_TRUE(factory->RegisterReference("native", manifest.skill_id, executor).ok());
    auto invocation = std::make_shared<agent::skill::SkillInvocationService>(
        registry, factory, std::make_shared<SkillSessionManager>());
    auto coordinator = std::make_shared<agent::skill::SkillToolCallCoordinator>(registry, invocation);
    auto llm = std::make_shared<ManualAsyncLlmClient>();
    auto memory = std::make_shared<SemanticMemoryContextProvider>(std::make_shared<FakeSemanticCache>());
    PersonaRuntimeOptions options{.default_model = "test-model"};
    options.skill_registry = registry;
    PersonaRuntime runtime(sessions, memory, analyzer, std::make_shared<FakeLlmClient>(), options,
        nullptr, nullptr, nullptr, core::LoggerAdapter::ForModule("test"), nullptr, llm, &io, coordinator);
    auto submit = [&](std::string text, bool enabled) {
        auto promise = std::make_shared<std::promise<core::Result<ChatResponse>>>();
        ChatRequest request;
        request.session_id = create.session_id;
        request.user_input = std::move(text);
        EXPECT_TRUE(runtime.SubmitChat(std::move(request), [promise](auto result) {
            promise->set_value(std::move(result));
        }, enabled).ok());
        return promise->get_future();
    };
    auto state = [&] { return sessions.GetSessionSnapshot(create.session_id).value().emotion_state; };
    auto first = submit("第一问", true);
    ASSERT_TRUE(llm->WaitForCount(1, 2s));
    ASSERT_EQ(llm->RequestAt(0).tools.size(), 1u);
    EXPECT_TRUE(analyzer->Texts().empty());
    llm->CompleteWithToolCall(0, "a", manifest.tool_name, R"({"user_utterance":"模型复述"})");
    ASSERT_TRUE(analyzer->WaitForCount(1));
    EXPECT_EQ(analyzer->Texts().front(), "第一问");
    analyzer->Complete(0, MakeEmotion("joy", 0.5));
    ASSERT_TRUE(llm->WaitForCount(2, 2s));
    const auto payload = nlohmann::json::parse(llm->RequestAt(1).messages.back().content);
    EXPECT_EQ(payload.at("has_guidance"), true);
    EXPECT_EQ(payload.at("emotion_prompt"), "自然回应喜悦");
    llm->Complete(1, "第一答");
    ASSERT_EQ(first.wait_for(2s), std::future_status::ready);
    ASSERT_TRUE(first.get().ok());
    EXPECT_EQ(state().turn_count, 0);

    auto second = submit("第二问", true);
    ASSERT_TRUE(llm->WaitForCount(3, 2s));
    llm->CompleteWithToolCall(2, "b", manifest.tool_name, "{}");
    // 复用第 1 轮已缓存的 user_emotion（"第一问" -> joy, 0.5），仅推理上一轮答复与当前用户输入。
    ASSERT_TRUE(analyzer->WaitForCount(2));
    analyzer->Complete(1, MakeEmotion("tenderness", 1));
    ASSERT_TRUE(analyzer->WaitForCount(3));
    EXPECT_EQ(analyzer->Texts(), (std::vector<std::string>{"第一问", "第一答", "第二问"}));
    analyzer->Complete(2, MakeEmotion("neutral", 0));
    ASSERT_TRUE(llm->WaitForCount(4, 2s));
    const auto tool = llm->RequestAt(3).messages.back().content;
    EXPECT_EQ(tool.find("valence"), std::string::npos);
    EXPECT_EQ(tool.find("arousal"), std::string::npos);
    EXPECT_EQ(nlohmann::json::parse(tool).at("emotion_prompt"),
              EmotionStateTracker::StateHintMap().at("tenderness") + "（只是淡淡的）");
    // 手算零噪声 OU（prev_user = joy@0.5, prev_ai = tenderness@1.0），不以被测 Update 作为预期值。
    const double v = std::tanh(0.4 / 1.3 * 0.15 + 0.05 * (0.1 - 0.28) + 0.35 * 0.6 + 0.25 * (0.5 * 0.8));
    const double a = std::tanh(0.6 * 0.1 + 0.4 * 0.28 - 0.05 * 0.15 + 0.35 * 0.3 + 0.25 * (0.5 * 0.6));
    EXPECT_NEAR(state().valence, v, 1e-10);
    llm->Complete(3, "第二答");
    ASSERT_EQ(second.wait_for(2s), std::future_status::ready);
    ASSERT_TRUE(second.get().ok());
    auto after = state();
    EXPECT_NEAR(after.valence, v, 1e-10);
    EXPECT_NEAR(after.arousal, a, 1e-10);
    EXPECT_EQ(after.prev_valence, 0);
    EXPECT_EQ(after.last_emotion, "tenderness");
    EXPECT_EQ(after.sustained_label, "tenderness");
    EXPECT_EQ(after.sustained_turns, 1);
    EXPECT_EQ(after.turn_count, 1);
    auto snapshot = sessions.ReadEmotionSnapshot(create.session_id);
    ASSERT_TRUE(snapshot.ok() && snapshot.value().last_committed_turn);
    EXPECT_EQ(snapshot.value().last_committed_turn->valence, after.valence);
    EXPECT_EQ(snapshot.value().last_committed_turn->arousal, after.arousal);

    auto disabled = submit("关闭", false);
    ASSERT_TRUE(llm->WaitForCount(5, 2s));
    EXPECT_TRUE(llm->RequestAt(4).tools.empty());
    EXPECT_EQ(llm->RequestAt(4).messages.front().content.find(manifest.tool_name), std::string::npos);
    llm->Complete(4, "关闭答复");
    ASSERT_EQ(disabled.wait_for(2s), std::future_status::ready);
    ASSERT_TRUE(disabled.get().ok());
    EXPECT_EQ(analyzer->Texts().size(), 3u);
    EXPECT_EQ(state().valence, after.valence);
    EXPECT_EQ(state().arousal, after.arousal);
    EXPECT_EQ(state().turn_count, 1);
    EXPECT_FALSE(sessions.ReadEmotionSnapshot(create.session_id).value().last_committed_turn);
}

TEST(PersonaRuntimeTest, EmotionSkillSkipsRecoveredTurnsDecaysGapsAndFencesConcurrentResults) {
    using namespace agent::service::persona;
    using namespace std::chrono_literals;
    core::ThreadPool compute({1, 32, "emotion-compute"});
    core::ThreadPool io({1, 32, "emotion-io"});
    ASSERT_TRUE(compute.Start().ok());
    ASSERT_TRUE(io.Start().ok());
    SessionManager sessions(compute, io);
    auto create = MakeSessionRequest();
    create.committed_turn_count = 30;
    create.committed_history.push_back({.user_input = "旧", .response = "旧答"});
    ASSERT_TRUE(sessions.CreateSession(create).ok());
    EXPECT_FALSE(sessions.ReadEmotionSnapshot(create.session_id).value().last_committed_turn);
    auto registry = std::make_shared<agent::skill::InMemorySkillRegistry>();
    ASSERT_TRUE(registry->Register(DefaultEmotionSkillManifest()).ok());
    PersonaRuntimeOptions options{.default_model = "test-model"};
    options.skill_registry = registry;
    auto memory = std::make_shared<SemanticMemoryContextProvider>(std::make_shared<FakeSemanticCache>());
    auto llm = std::make_shared<FakeLlmClient>();
    auto analyzer = std::make_shared<ManualAsyncEmotionAnalyzer>();
    PersonaRuntime runtime(sessions, memory, analyzer, llm, options);
    for (int i = 0; i < 4; ++i) {
        std::promise<core::Result<ChatResponse>> done;
        ChatRequest request;
        request.session_id = create.session_id;
        request.user_input = std::to_string(i);
        ASSERT_TRUE(runtime.SubmitChat(std::move(request), [&](auto result) {
            done.set_value(std::move(result));
        }).ok());
        ASSERT_TRUE(done.get_future().get().ok());
    }
    EXPECT_TRUE(analyzer->Texts().empty());
    EXPECT_EQ(sessions.ReadEmotionSnapshot(create.session_id).value().skipped_turns, 3u);
    EmotionSkillExecutor executor(sessions, analyzer, compute);
    auto start = [&](std::string id, std::string args = "{}") {
        auto done = std::make_shared<std::promise<agent::skill::SkillResult>>();
        agent::skill::SkillExecutionRequest request;
        request.session_id = create.session_id;
        request.execution_id = std::move(id);
        request.call.arguments_json = std::move(args);
        EXPECT_TRUE(executor.Start(request, {[done](auto result) { done->set_value(std::move(result)); }}).ok());
        return done->get_future();
    };
    auto first = start("first");
    auto race = start("race");
    ASSERT_TRUE(analyzer->WaitForCount(2));
    analyzer->Complete(0, MakeEmotion("anger", 0.7));
    ASSERT_TRUE(analyzer->WaitForCount(3));
    analyzer->Complete(2, MakeEmotion("joy", 0.9));
    ASSERT_EQ(first.wait_for(2s), std::future_status::ready);
    analyzer->Complete(1, MakeEmotion("joy", 1));
    ASSERT_TRUE(analyzer->WaitForCount(4));
    analyzer->Complete(3, MakeEmotion("joy", 1));
    ASSERT_EQ(race.wait_for(2s), std::future_status::ready);
    EXPECT_EQ(first.get().result_json, race.get().result_json);
    auto repeat = start("repeat");
    ASSERT_EQ(repeat.wait_for(2s), std::future_status::ready);
    EXPECT_EQ(analyzer->Texts().size(), 4u);
    EmotionStateTracker expected(create.emotion_state_config);
    for (int i = 0; i < 3; ++i) expected.DecayTurn();
    ASSERT_TRUE(expected.Update("anger", 0.7, "joy", 0.9).ok());
    auto actual = sessions.GetSessionSnapshot(create.session_id).value().emotion_state;
    EXPECT_EQ(actual.turn_count, 4);
    EXPECT_EQ(actual.prev_valence, expected.state().prev_valence);
    EXPECT_EQ(actual.valence, expected.state().valence);
    EXPECT_EQ(actual.arousal, expected.state().arousal);
    auto failed = start("timeout", R"({"user_utterance":"回退"})");
    ASSERT_TRUE(analyzer->WaitForCount(5));
    EXPECT_EQ(analyzer->Texts().back(), "回退");
    analyzer->Complete(4, core::Status::Error(core::ErrorCode::Timeout, "test deadline"));
    auto degraded = failed.get();
    EXPECT_TRUE(degraded.status.ok());
    EXPECT_EQ(nlohmann::json::parse(degraded.result_json).at("has_guidance"), false);
    auto cancelled = start("cancel", R"({"user_utterance":"取消"})");
    ASSERT_TRUE(analyzer->WaitForCount(6));
    ASSERT_TRUE(executor.Cancel("cancel").ok());
    EXPECT_EQ(cancelled.get().status.code(), core::ErrorCode::Cancelled);
    auto stopped = start("stop", R"({"user_utterance":"关停"})");
    ASSERT_TRUE(analyzer->WaitForCount(7));
    executor.Stop();
    EXPECT_EQ(stopped.get().status.code(), core::ErrorCode::Cancelled);
    analyzer->Complete(5, MakeEmotion("joy", 1));
    analyzer->Complete(6, MakeEmotion("joy", 1));
}

}
