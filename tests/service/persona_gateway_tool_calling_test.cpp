#include "persona_gateway_server.h"
#include "persona_interaction.h"
#include "gateway_session_affinity_scheduler.h"
#include "beast_http_client.h"
#include "llm_protocol.h"
#include "../../src/skill/skill_executor.h"
#include "../../src/service/agent/agent_task_runtime.h"
#include <boost/asio/io_context.hpp>
#include <boost/asio/executor_work_guard.hpp>
#include <thread>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <filesystem>
#include <mutex>
#include <future>
#include <set>

namespace {

namespace gateway = agent::service::gateway;
namespace persona = agent::service::persona;
namespace skill = agent::skill;
namespace llm = agent::llm;
using Json = nlohmann::json;

constexpr auto kSession = "gateway-tool-session";
constexpr auto kUser = "gateway-tool-user";
constexpr auto kSkill = "test.lookup";
constexpr auto kCall = "gateway-tool-call";

class TestMemory final : public persona::IMemoryContextProvider {
public:
    core::Result<persona::RecalledContext> BuildContext(
        const persona::MemoryContextRequest&) override {
        return persona::RecalledContext{};
    }
    core::Status AdmitTurn(std::string_view, std::string_view, std::string_view,
                           const persona::ConversationTurn&, std::string_view) override {
        ++admissions;
        return core::Status::Ok();
    }
    std::atomic<int> admissions{0};
};

class TestToolMemory final : public persona::IToolMemoryProvider {
public:
    core::Result<persona::ToolMemoryContext> Query(const persona::ToolMemoryQuery&) override {
        persona::ToolMemoryContext context;
        context.hit = true;
        context.prompt_block = "Use test_lookup to retrieve the requested fact.";
        context.tools.push_back({"test_lookup", "retrieve a fact",
                                 R"({"type":"object","properties":{}})"});
        return context;
    }
};

class ImmediateExecutor final : public skill::ISkillExecutor {
public:
    core::Result<persona::SkillSessionSnapshot> Start(
        const skill::SkillExecutionRequest& request,
        skill::SkillExecutionCallbacks callbacks) override {
        ++starts;
        EXPECT_EQ(request.session_id, kSession);
        EXPECT_EQ(request.user_uuid, kUser);
        EXPECT_EQ(request.call.skill_id, kSkill);
        skill::SkillResult result;
        result.call_id = request.call.call_id;
        result.result_json = result_json;
        result.provenance_json = R"({"source_id":"published-card","version":"kb-test-1"})";
        callbacks.on_result(std::move(result));
        return persona::SkillSessionSnapshot{};
    }
    core::Status Cancel(std::string_view) override { return core::Status::Ok(); }
    std::atomic<int> starts{0};
    std::string result_json = R"({"fact":"verified"})";
};

class CompletedLlmOperation final : public llm::IAsyncLlmOperation {
public:
    // 测试客户端在接纳调用时已完成回调，取消已完成的操作没有副作用。
    void Cancel() noexcept override {}
};

class ToolCallingLlm final : public llm::ILlmClient, public llm::IAsyncLlmClient,
                             public llm::IAsyncStreamingLlmClient {
public:
    core::Result<llm::ChatCompletionResponse> Complete(
        const llm::ChatCompletionRequest& request) override {
        if (auto status = llm::ValidateChatCompletionRequest(request); !status.ok()) {
            return status;
        }
        std::lock_guard lock(mutex_);
        requests_.push_back(request);
        llm::ChatCompletionResponse response;
        response.model = "gateway-tool-test";
        response.prompt_tokens = 11;
        response.completion_tokens = 3;
        response.total_tokens = 14;
        response.finish_reason = "stop";
        if (!skip_tools && (requests_.size() <= tool_rounds || repeat_tool_calls)) {
            response.content = "tool planning text";
            response.reasoning_content = "tool planning reasoning";
            response.tool_calls.push_back({requests_.size() == 1 ? std::string(kCall) : std::string(kCall) + "-" + std::to_string(requests_.size()), "test_lookup", "{}"});
        } else {
            response.content = "grounded final reply";
        }
        return response;
    }
    core::Result<std::shared_ptr<llm::IAsyncLlmOperation>> CompleteAsync(
        llm::ChatCompletionRequest request, Callback callback) override {
        ++async_calls;
        callback(Complete(request));
        return std::shared_ptr<llm::IAsyncLlmOperation>(
            std::make_shared<CompletedLlmOperation>());
    }
    std::vector<llm::ChatCompletionRequest> Requests() const {
        std::lock_guard lock(mutex_);
        return requests_;
    }
    core::Result<std::shared_ptr<llm::IAsyncLlmOperation>> CompleteStreamingAsync(
        llm::ChatCompletionRequest request, llm::LlmEventSink sink, Callback callback) override {
        ++async_calls;
        auto response = Complete(request);
        if (!response.ok()) return response.status();
        llm::LlmProtocolContext context;
        context.event_sink = std::move(sink);
        auto created = llm::ChatCompletionsProtocol{}.CreateStreamDecoder(request, context);
        if (!created.ok()) return created.status();
        auto decoder = std::move(created).value();
        auto feed = [&](Json delta, Json finish = nullptr) {
            return decoder->Feed("data: " + Json{{"id", "tool-generation"}, {"model", "gateway-tool-test"},
                {"choices", Json::array({{{"index", 0}, {"delta", delta}, {"finish_reason", finish}}})}}.dump() + "\n\n");
        };
        auto status = feed({{"content", response.value().content},
                            {"reasoning_content", response.value().reasoning_content.value_or("")}});
        if (status.ok() && !response.value().tool_calls.empty()) {
            const auto& call = response.value().tool_calls.front();
            status = feed({{"tool_calls", Json::array({{{"index", 0}, {"id", call.id}, {"type", "function"},
                {"function", {{"name", call.name}, {"arguments", call.arguments_json}}}}})}}, "tool_calls");
        } else if (status.ok()) status = feed(Json::object(), "stop");
        if (status.ok()) status = decoder->Feed("data: [DONE]\n\n");
        callback(status.ok() ? decoder->Finish() : core::Result<llm::ChatCompletionResponse>(status));
        return std::shared_ptr<llm::IAsyncLlmOperation>(std::make_shared<CompletedLlmOperation>());
    }
    std::atomic<int> async_calls{0};
    bool repeat_tool_calls = false;
    bool skip_tools = false;
    std::size_t tool_rounds = 1;
private:
    mutable std::mutex mutex_;
    std::vector<llm::ChatCompletionRequest> requests_;
};

struct Harness {
    std::shared_ptr<TestMemory> memory = std::make_shared<TestMemory>();
    std::shared_ptr<ToolCallingLlm> llm_client = std::make_shared<ToolCallingLlm>();
    std::shared_ptr<skill::InMemorySkillRegistry> registry =
        std::make_shared<skill::InMemorySkillRegistry>();
    std::shared_ptr<skill::InMemorySkillExecutorFactory> factory =
        std::make_shared<skill::InMemorySkillExecutorFactory>();
    std::shared_ptr<persona::SkillSessionManager> sessions =
        std::make_shared<persona::SkillSessionManager>();
    std::shared_ptr<ImmediateExecutor> executor = std::make_shared<ImmediateExecutor>();

    Harness(bool prefetch = false) {
        skill::SkillManifest manifest;
        manifest.skill_id = kSkill;
        manifest.tool_name = "test_lookup";
        manifest.version = "1.0.0";
        manifest.description = "retrieve a fact";
        manifest.executor.reference = kSkill;
        if (prefetch) {
            manifest.exposure = skill::ToolExposure::Always;
            manifest.execution = skill::ToolExecution::Prefetch;
            manifest.read_only = true;
        }
        EXPECT_TRUE(registry->Register(std::move(manifest)).ok());
        EXPECT_TRUE(factory->RegisterReference("native", kSkill, executor).ok());
    }

    gateway::PersonaGatewayServerOptions Options() const {
        gateway::PersonaGatewayServerOptions options;
        options.http.address = "127.0.0.1";
        options.http.port = 0;
        options.http.io_threads = 1;
        options.compute_pool.worker_count = 1;
        options.io_pool.worker_count = 1;
        options.compute_pool.queue_capacity = 32;
        options.io_pool.queue_capacity = 32;
        options.runtime.default_model = "gateway-tool-test";
        gateway::PersonaMetadataRecord metadata;
        metadata.user_uuid = kUser;
        metadata.persona_id = "tool-persona";
        metadata.personality.name = "tool-persona";
        options.default_personas.push_back(std::move(metadata));
        return options;
    }

    gateway::PersonaGatewayServerDependencies Dependencies(bool async) const {
        gateway::PersonaGatewayServerDependencies dependencies;
        dependencies.memory_provider = memory;
        dependencies.emotion_analyzer = std::make_shared<persona::NeutralEmotionAnalyzer>();
        dependencies.llm_client = llm_client;
        if (async) dependencies.async_llm_client = llm_client;
        dependencies.tool_memory_provider = std::make_shared<TestToolMemory>();
        dependencies.skill_registry = registry;
        dependencies.skill_session_manager = sessions;
        dependencies.skill_executor_factory = factory;
        return dependencies;
    }

    void CheckFollowUp(bool async, bool has_executor = true) const {
        const auto requests = llm_client->Requests();
        ASSERT_EQ(requests.size(), 2u);
        ASSERT_EQ(requests.front().tools.size(), 1u);
        EXPECT_EQ(requests.front().tools.front().name, "test_lookup");
        const auto& messages = requests.back().messages;
        ASSERT_GE(messages.size(), 2u);
        ASSERT_EQ(messages.back().role, llm::ChatRole::Tool);
        EXPECT_EQ(messages.back().tool_call_id, kCall);
        const auto& assistant = messages[messages.size() - 2];
        ASSERT_EQ(assistant.role, llm::ChatRole::Assistant);
        ASSERT_EQ(assistant.tool_calls.size(), 1u);
        EXPECT_EQ(assistant.tool_calls.front().id, kCall);
        EXPECT_EQ(assistant.content, "tool planning text");
        EXPECT_EQ(assistant.reasoning_content, "tool planning reasoning");
        const auto output = Json::parse(messages.back().content);
        if (has_executor) {
            EXPECT_EQ(output.at("fact"), "verified");
            EXPECT_EQ(output.at("provenance").at("source_id"), "published-card");
        } else {
            EXPECT_EQ(output.at("error").at("code"),
                      static_cast<int>(core::ErrorCode::NotFound));
        }
        EXPECT_EQ(executor->starts.load(), has_executor ? 1 : 0);
        EXPECT_EQ(llm_client->async_calls.load(), async ? 2 : 0);
        EXPECT_EQ(memory->admissions.load(), 1);
    }
};

void CreateSession(gateway::PersonaGatewayServer& server) {
    gateway::CreateSessionGatewayRequest request;
    request.session_id = kSession;
    request.user_uuid = kUser;
    request.persona_id = "tool-persona";
    auto created = server.service().CreateSession(std::move(request));
    ASSERT_TRUE(created.ok()) << created.status().message();
}

void Chat(gateway::PersonaGatewayServer& server) {
    gateway::ChatGatewayRequest request;
    request.session_id = kSession;
    request.authenticated_user_uuid = kUser;
    request.message = "retrieve the fact";
    auto reply = server.service().Chat(std::move(request));
    ASSERT_TRUE(reply.ok()) << reply.status().message();
    EXPECT_EQ(reply.value().content, "grounded final reply");
    auto snapshot = server.sessions().GetSessionSnapshot(kSession);
    ASSERT_TRUE(snapshot.ok());
    EXPECT_EQ(snapshot.value().recent_turn_count, 1u);
}

class GatewayToolCallingTest : public testing::TestWithParam<bool> {};

TEST_P(GatewayToolCallingTest, AutomaticallyAssemblesCoordinatorAndCompletesSkill) {
    Harness harness;
    gateway::PersonaGatewayServer server(harness.Options(), harness.Dependencies(GetParam()));
    ASSERT_TRUE(server.Start().ok());
    CreateSession(server);
    Chat(server);
    harness.CheckFollowUp(GetParam());
    auto skill_session = harness.sessions->Get(kSession, kSkill);
    ASSERT_TRUE(skill_session.ok());
    ASSERT_TRUE(skill_session.value().has_value());
    EXPECT_EQ(skill_session.value()->state, persona::SkillSessionState::Closed);
}

TEST_P(GatewayToolCallingTest, DefaultEmptyFactoryReturnsStructuredToolError) {
    Harness harness;
    auto dependencies = harness.Dependencies(GetParam());
    dependencies.skill_executor_factory.reset();
    gateway::PersonaGatewayServer server(harness.Options(), std::move(dependencies));
    ASSERT_TRUE(server.Start().ok());
    CreateSession(server);
    Chat(server);
    harness.CheckFollowUp(GetParam(), false);
}

TEST_P(GatewayToolCallingTest, ExplicitCoordinatorOverridesAutomaticAssembly) {
    Harness harness;
    auto dependencies = harness.Dependencies(GetParam());
    dependencies.skill_executor_factory = std::make_shared<skill::InMemorySkillExecutorFactory>();
    auto invocation = std::make_shared<skill::SkillInvocationService>(
        harness.registry, harness.factory, harness.sessions);
    dependencies.skill_tool_coordinator = std::make_shared<skill::SkillToolCallCoordinator>(
        harness.registry, std::move(invocation));
    gateway::PersonaGatewayServer server(harness.Options(), std::move(dependencies));
    ASSERT_TRUE(server.Start().ok());
    CreateSession(server);
    Chat(server);
    harness.CheckFollowUp(GetParam());
}

// SQLite 测试文件由 RAII 清理，真实 socket E2E 无需外部数据库或上游模型。
class TestAuthDatabase {
public:
    TestAuthDatabase()
        : path(std::filesystem::temp_directory_path() /
               ("gateway_tool_auth_" + std::to_string(
                    std::chrono::steady_clock::now().time_since_epoch().count()) + ".sqlite")) {}
    ~TestAuthDatabase() {
        std::error_code ignored;
        std::filesystem::remove(path, ignored);
        std::filesystem::remove(path.string() + "-wal", ignored);
        std::filesystem::remove(path.string() + "-shm", ignored);
    }
    std::filesystem::path path;
};

void CheckHttpToolTurn(bool async, bool openai) {
    Harness harness;
    TestAuthDatabase database;
    auto options = harness.Options();
    options.enable_llm_dev_routes = openai;
    auto keys = gateway::GenerateDevelopmentRsaKeyPair();
    ASSERT_TRUE(keys.ok()) << keys.status().message();
    options.auth.enabled = true;
    options.auth.require_auth_for_api = true;
    options.auth.allow_dev_identity = false;
    options.auth.enable_dev_registration = true;
    options.auth.public_key_pem = keys.value().public_key_pem;
    options.auth.private_key_pem = keys.value().private_key_pem;
    options.auth.session_database_path = database.path.string();
    gateway::PersonaGatewayServer server(std::move(options), harness.Dependencies(async));
    ASSERT_TRUE(server.Start().ok());
    auto client = agent::net::BeastHttpClient::Create({});
    ASSERT_TRUE(client.ok());
    std::string cookie;
    auto post = [&](std::string_view target, const Json& body) {
        agent::net::HttpClientRequest request;
        request.url = "http://127.0.0.1:" + std::to_string(server.port()) + std::string(target);
        request.headers.push_back({"Content-Type", "application/json"});
        if (!cookie.empty()) request.headers.push_back({"Cookie", cookie});
        if (target == "/v1/chat/completions") {
            request.headers.push_back({"X-Session-Id", kSession});
            request.headers.push_back({"X-Persona-Id", "tool-persona"});
        }
        request.body = body.dump();
        request.timeout_ms = 5000;
        return client.value()->Execute(request);
    };
    auto auth = post("/api/auth/register", {{"userUuid", kUser}, {"ttlSeconds", 60}});
    ASSERT_TRUE(auth.ok()) << auth.status().message();
    ASSERT_EQ(auth.value().status, 200) << auth.value().body;
    for (const auto& header : auth.value().headers) {
        if (header.name == "Set-Cookie") cookie = header.value;
    }
    ASSERT_FALSE(cookie.empty());
    auto create = post("/api/session/create", {{"sessionId", kSession}, {"personaId", "tool-persona"}});
    ASSERT_TRUE(create.ok()) << create.status().message();
    ASSERT_EQ(create.value().status, 200) << create.value().body;
    auto chat = openai ? post("/v1/chat/completions", {
        {"model", "test"}, {"messages", Json::array({{{"role","user"},{"content","retrieve the fact"}}})}
    }) : post("/api/chat/message", {{"sessionId", kSession}, {"message", "retrieve the fact"}});
    ASSERT_TRUE(chat.ok()) << chat.status().message();
    ASSERT_EQ(chat.value().status, 200) << chat.value().body;
    const auto body = Json::parse(chat.value().body);
    if (openai) {
        EXPECT_EQ(body.at("object"), "chat.completion");
        EXPECT_EQ(body.at("choices").at(0).at("message").at("content"), "grounded final reply");
    } else {
        EXPECT_TRUE(body.at("ok").get<bool>());
        EXPECT_EQ(body.at("data").at("reply").at("content"), "grounded final reply");
        EXPECT_EQ(body.at("data").at("turnIndex"), 1);
    }
    harness.CheckFollowUp(async);
}

TEST_P(GatewayToolCallingTest, HttpChatRunsToolAndReturnsGroundedFollowUp) {
    CheckHttpToolTurn(GetParam(), false);
}

TEST_P(GatewayToolCallingTest, OpenAiChatRunsToolAndReturnsGroundedFollowUp) {
    CheckHttpToolTurn(GetParam(), true);
}

INSTANTIATE_TEST_SUITE_P(SyncAndAsync, GatewayToolCallingTest, testing::Bool());

// 真实 HTTP → Persona → spawn → 独立子任务 → 两轮查询 → 主代理最终回答。
// 模型使用确定性夹具；验证运行时闭环，不把它计作真实模型质量实验。
TEST(GatewaySubagentE2E, HttpDelegationCommitsOnlyParentTurn) {
    class DelegatingLlm final : public llm::ILlmClient, public llm::IAsyncLlmClient {
    public:
        core::Result<llm::ChatCompletionResponse> Complete(const llm::ChatCompletionRequest& request) override {
            llm::ChatCompletionResponse result;
            const auto observations = std::count_if(request.messages.begin(), request.messages.end(),
                [](const auto& message) { return message.role == llm::ChatRole::Tool; });
            const bool child = std::any_of(request.tools.begin(), request.tools.end(),
                [](const auto& tool) { return tool.name == "complete_task"; });
            if (child) {
                if (observations < 2)
                    result.tool_calls.push_back({"query-" + std::to_string(observations), "test_lookup", "{}"});
                else result.tool_calls.push_back({"finish", "complete_task", R"({"summary":"verified child evidence"})"});
            } else if (!observations) {
                result.tool_calls.push_back({"delegate", "spawn_agent", R"({"task":"retrieve and verify evidence","timeout_ms":5000})"});
            } else {
                EXPECT_NE(request.messages.back().content.find("verified child evidence"), std::string::npos);
                result.content = "grounded parent reply";
            }
            return result;
        }
        core::Result<std::shared_ptr<llm::IAsyncLlmOperation>> CompleteAsync(
            llm::ChatCompletionRequest request, Callback callback) override {
            class Operation final : public llm::IAsyncLlmOperation { public: void Cancel() noexcept override {} };
            callback(Complete(request));
            return std::shared_ptr<llm::IAsyncLlmOperation>(std::make_shared<Operation>());
        }
    };
    class Context final : public agent::runtime::ISubagentContextProvider {
    public:
        core::Result<agent::runtime::AgentTaskRequest> Prepare(const skill::SkillExecutionRequest&) const override {
            agent::runtime::AgentTaskRequest request;
            request.allowed_skill_ids = {kSkill};
            return request;
        }
    };
    struct ChildHost {
        boost::asio::io_context io;
        boost::asio::executor_work_guard<boost::asio::io_context::executor_type> guard{io.get_executor()};
        std::shared_ptr<core::ThreadPool> pool = std::make_shared<core::ThreadPool>(
            core::ThreadPoolOptions{.worker_count = 1});
        std::shared_ptr<agent::runtime::AgentTaskRuntime> runtime;
        std::jthread thread;
        ChildHost() : thread([this] { io.run(); }) {}
        ~ChildHost() {
            if (runtime) runtime->Close();
            pool->Shutdown(true);
            guard.reset(); io.stop();
        }
    } child;
    ASSERT_TRUE(child.pool->Start().ok());
    Harness harness;
    auto model = std::make_shared<DelegatingLlm>();
    agent::runtime::AgentTaskOptions task_options;
    task_options.model = "subagent-fixture";
    child.runtime = std::make_shared<agent::runtime::AgentTaskRuntime>(model, harness.registry,
        harness.factory, skill::MakeSkillDeadlineScheduler(child.io.get_executor(), *child.pool), child.pool, task_options);
    auto parent_registry = std::make_shared<skill::InMemorySkillRegistry>();
    ASSERT_TRUE(parent_registry->Register(agent::runtime::SubagentSkillManifest()).ok());
    auto parent_factory = std::make_shared<skill::InMemorySkillExecutorFactory>();
    ASSERT_TRUE(parent_factory->RegisterReference("native", "agent.spawn",
        std::make_shared<agent::runtime::SubagentSkillExecutor>(child.runtime, std::make_shared<Context>())).ok());
    auto dependencies = harness.Dependencies(true);
    dependencies.llm_client = model; dependencies.async_llm_client = model;
    dependencies.skill_registry = parent_registry;
    dependencies.skill_executor_factory = parent_factory;
    dependencies.tool_memory_provider.reset();
    TestAuthDatabase database;
    auto options = harness.Options();
    auto keys = gateway::GenerateDevelopmentRsaKeyPair();
    ASSERT_TRUE(keys.ok());
    options.auth.enabled = true;
    options.auth.require_auth_for_api = true;
    options.auth.allow_dev_identity = false;
    options.auth.enable_dev_registration = true;
    options.auth.public_key_pem = keys.value().public_key_pem;
    options.auth.private_key_pem = keys.value().private_key_pem;
    options.auth.session_database_path = database.path.string();
    gateway::PersonaGatewayServer server(options, std::move(dependencies));
    ASSERT_TRUE(server.Start().ok());
    auto client = agent::net::BeastHttpClient::Create({});
    ASSERT_TRUE(client.ok());
    std::string cookie;
    auto post = [&](std::string target, Json body) {
        agent::net::HttpClientRequest request;
        request.url = "http://127.0.0.1:" + std::to_string(server.port()) + target;
        request.headers.push_back({"Content-Type", "application/json"});
        if (!cookie.empty()) request.headers.push_back({"Cookie", cookie});
        request.body = body.dump(); request.timeout_ms = 5000;
        return client.value()->Execute(request);
    };
    auto auth = post("/api/auth/register", {{"userUuid", kUser}, {"ttlSeconds", 60}});
    ASSERT_TRUE(auth.ok()); ASSERT_EQ(auth.value().status, 200);
    for (const auto& header : auth.value().headers) if (header.name == "Set-Cookie") cookie = header.value;
    ASSERT_FALSE(cookie.empty());
    auto create = post("/api/session/create", {{"sessionId", kSession}, {"personaId", "tool-persona"}});
    ASSERT_TRUE(create.ok()); ASSERT_EQ(create.value().status, 200);
    auto reply = post("/api/chat/message", {{"sessionId", kSession}, {"message", "delegate evidence research"}});
    ASSERT_TRUE(reply.ok()); ASSERT_EQ(reply.value().status, 200) << reply.value().body;
    EXPECT_EQ(Json::parse(reply.value().body).at("data").at("reply").at("content"), "grounded parent reply");
    EXPECT_EQ(harness.executor->starts, 2);
    EXPECT_EQ(harness.memory->admissions, 1);
    auto snapshot = server.sessions().GetSessionSnapshot(kSession);
    ASSERT_TRUE(snapshot.ok()); EXPECT_EQ(snapshot.value().recent_turn_count, 1U);
}

class DenyingPolicy final : public skill::ISkillToolPolicy {
public:
    core::Status Authorize(const skill::SkillToolCallContext& context,
        const skill::SkillCall&, const skill::SkillManifest&) const override {
        EXPECT_EQ(context.user_uuid, kUser);
        return core::Status::Error(core::ErrorCode::PermissionDenied, "trusted business context denied tool");
    }
    core::Status ValidateResult(const skill::SkillToolCallContext&, const skill::SkillCall&,
        const skill::SkillManifest&, const skill::SkillResult&) const override { return core::Status::Ok(); }
};

TEST_P(GatewayToolCallingTest, RuntimeOptionsCarryBusinessAuthorizationToActualToolMessage) {
    Harness harness;
    auto options = harness.Options();
    options.runtime.skill_tool_policy = std::make_shared<DenyingPolicy>();
    options.runtime.tool_result_format = skill::ToolResultFormat::EnvelopeV1;
    gateway::PersonaGatewayServer server(options, harness.Dependencies(GetParam()));
    ASSERT_TRUE(server.Start().ok());
    CreateSession(server);
    Chat(server);
    EXPECT_EQ(harness.executor->starts.load(), 0);
    const auto requests = harness.llm_client->Requests();
    ASSERT_EQ(requests.size(), 2u);
    const auto result = Json::parse(requests.back().messages.back().content);
    EXPECT_EQ(result["schema_version"], "agentloom.tool-result.v1");
    EXPECT_EQ(result["status"], "error");
    EXPECT_EQ(result["error"]["code"], static_cast<int>(core::ErrorCode::PermissionDenied));
}

TEST_P(GatewayToolCallingTest, RepeatedToolRequestFailsAfterOneRoundWithoutCommit) {
    Harness harness;
    harness.llm_client->repeat_tool_calls = true;
    gateway::PersonaGatewayServer server(harness.Options(), harness.Dependencies(GetParam()));
    ASSERT_TRUE(server.Start().ok());
    CreateSession(server);
    gateway::ChatGatewayRequest request;
    request.session_id = kSession;
    request.authenticated_user_uuid = kUser;
    request.message = "retrieve the fact";
    const auto response = server.service().Chat(request);
    EXPECT_EQ(response.status().code(), core::ErrorCode::FailedPrecondition);
    EXPECT_EQ(harness.executor->starts.load(), 1);
    EXPECT_EQ(harness.llm_client->Requests().size(), 2u);
    EXPECT_EQ(harness.memory->admissions.load(), 0);
    EXPECT_EQ(server.sessions().GetSessionSnapshot(kSession).value().recent_turn_count, 0u);
}

TEST(GatewayToolCallingConfigurationTest, RejectsExecutorFactoryWithoutSkillDependencies) {
    Harness harness;
    auto dependencies = harness.Dependencies(false);
    dependencies.skill_session_manager.reset();
    gateway::PersonaGatewayServer server(harness.Options(), std::move(dependencies));
    auto started = server.Start();
    EXPECT_EQ(started.code(), core::ErrorCode::FailedPrecondition);
}

TEST(GatewayToolCallingStreamingTest, HidesFirstRoundTextDistinguishesGenerationsAndCommitsOnce) {
    Harness harness;
    gateway::PersonaGatewayServer server(harness.Options(), harness.Dependencies(true));
    ASSERT_TRUE(server.Start().ok());
    CreateSession(server);
    gateway::ChatGatewayRequest request;
    request.session_id = kSession;
    request.authenticated_user_uuid = kUser;
    request.trace_id = "stream-tool-turn";
    request.message = "retrieve the fact";
    request.stream = true;
    std::vector<llm::LlmStreamEvent> events;
    request.event_sink = [&](const auto& event) { events.push_back(event); return core::Status::Ok(); };
    std::promise<core::Result<gateway::ChatGatewayResponse>> completion;
    auto future = completion.get_future();
    ASSERT_TRUE(server.service().SubmitChat(request, [&](auto result) { completion.set_value(std::move(result)); }).ok());
    ASSERT_EQ(future.wait_for(std::chrono::seconds(3)), std::future_status::ready);
    auto result = future.get();
    ASSERT_TRUE(result.ok()) << result.status().message();
    EXPECT_EQ(result.value().content, "grounded final reply");
    std::string text;
    std::set<std::string> generations;
    int tool_states = 0;
    for (std::size_t i = 0; i < events.size(); ++i) {
        EXPECT_EQ(events[i].sequence, i + 1);
        EXPECT_EQ(events[i].request_id, "stream-tool-turn");
        generations.insert(events[i].generation_id);
        if (events[i].kind == llm::LlmStreamEventKind::TextDelta) text += events[i].text;
        if (events[i].kind == llm::LlmStreamEventKind::ToolExecutionState) ++tool_states;
    }
    EXPECT_EQ(text, "grounded final reply");
    EXPECT_EQ(generations.size(), 2);
    EXPECT_EQ(tool_states, 2);
    harness.CheckFollowUp(true);
}

class CountingEmotionAnalyzer final : public persona::IEmotionAnalyzer, public persona::IAsyncEmotionAnalyzer {
public:
    core::Result<persona::EmotionAnalysis> Analyze(std::string_view text, std::string_view,
        std::shared_ptr<const persona::PersonalityConfig>) override {
        ++sync_calls;
        return ResultFor(text);
    }

    core::Status AnalyzeAsync(std::string text, std::string,
        std::shared_ptr<const persona::PersonalityConfig>, AnalyzeCompletion completion) override {
        ++async_calls;
        completion(ResultFor(text));
        return core::Status::Ok();
    }

    std::atomic<int> sync_calls{0};
    std::atomic<int> async_calls{0};
    bool fail_reply = false;

private:
    core::Result<persona::EmotionAnalysis> ResultFor(std::string_view text) const {
        if (fail_reply && text == "grounded final reply")
            return core::Status::Error(core::ErrorCode::Unavailable, "reply emotion unavailable");
        persona::EmotionAnalysis analysis;
        analysis.emotion.primary = "joy";
        analysis.emotion.intensity = 0.9;
        analysis.emotion.probabilities = {{"joy", 1.0}};
        return analysis;
    }
};

enum class EmotionTurnMode { Sync, Async, Stream };
class PersonaInteractionEmotionTest : public testing::TestWithParam<EmotionTurnMode> {};

TEST_P(PersonaInteractionEmotionTest, TurnSwitchPreservesSessionStateAndProviderErrors) {
    const bool async = GetParam() != EmotionTurnMode::Sync;
    const bool stream = GetParam() == EmotionTurnMode::Stream;
    core::ThreadPool compute({1, 32, "emotion-compute"});
    core::ThreadPool io({1, 32, "emotion-io", std::make_shared<persona::GatewaySessionAffinityScheduler>()});
    ASSERT_TRUE(compute.Start().ok());
    ASSERT_TRUE(io.Start().ok());
    persona::SessionManager sessions(compute, io);
    auto emotion = std::make_shared<CountingEmotionAnalyzer>();
    auto llm_client = std::make_shared<ToolCallingLlm>();
    llm_client->skip_tools = true;
    persona::PersonaRuntime runtime(sessions, std::make_shared<TestMemory>(), emotion, llm_client,
        persona::PersonaRuntimeOptions{.default_model = "emotion-test"}, nullptr, nullptr, nullptr,
        core::LoggerAdapter::ForModule("test"), nullptr, async ? llm_client : nullptr);
    persona::PersonaInteraction interaction(sessions, runtime);
    persona::CreateSessionRequest create;
    create.session_id = kSession;
    create.user_uuid = kUser;
    create.persona_id = "test-persona";
    create.personality.name = create.persona_id;
    create.emotion_state_config.noise_sigma = 0.0;
    ASSERT_TRUE(interaction.CreateSession(create).ok());

    auto submit = [&](std::optional<bool> enabled) -> core::Result<persona::ChatResponse> {
        persona::PersonaTurnRequest request;
        request.trusted_user_uuid = kUser;
        request.turn.session_id = kSession;
        request.turn.user_input = "hello";
        request.turn.stream = stream;
        auto streamed = std::make_shared<std::string>();
        request.turn.event_sink = [streamed](const auto& event) {
            if (event.kind == llm::LlmStreamEventKind::TextDelta) *streamed += event.text;
            return core::Status::Ok();
        };
        if (enabled.has_value()) request.emotion_enable = *enabled;
        auto promise = std::make_shared<std::promise<core::Result<persona::ChatResponse>>>();
        auto future = promise->get_future();
        auto status = interaction.SubmitTurn(std::move(request), [promise](auto result) {
            promise->set_value(std::move(result));
        });
        if (!status.ok()) return status;
        if (future.wait_for(std::chrono::seconds(3)) != std::future_status::ready)
            return core::Status::Error(core::ErrorCode::Unavailable, "turn completion timed out");
        if (stream) EXPECT_EQ(*streamed, "grounded final reply");
        return future.get();
    };

    // 先运行缺省开启的回合，确保后续比较针对已有历史的 OU 状态。
    auto first = submit(std::nullopt);
    ASSERT_TRUE(first.ok()) << first.status().message();
    EXPECT_EQ(first.value().user_emotion.emotion.primary, "joy");
    EXPECT_EQ(first.value().ai_emotion.emotion.primary, "joy");
    EXPECT_EQ(emotion->sync_calls.load(), async ? 0 : 2);
    EXPECT_EQ(emotion->async_calls.load(), async ? 2 : 0);
    auto before = sessions.GetSessionSnapshot(kSession).value().emotion_state;
    ASSERT_EQ(before.turn_count, 1);

    emotion->fail_reply = true;
    auto skipped = submit(false);
    ASSERT_TRUE(skipped.ok()) << skipped.status().message();
    EXPECT_EQ(skipped.value().turn_index, 2u);
    for (const auto& analysis : {skipped.value().user_emotion, skipped.value().ai_emotion}) {
        EXPECT_EQ(analysis.emotion.primary, "neutral");
        EXPECT_EQ(analysis.emotion.intensity, 0.0);
        EXPECT_EQ(analysis.emotion.primary_prob, 1.0);
        EXPECT_EQ(analysis.emotion.probabilities.size(), 1u);
        EXPECT_EQ(analysis.emotion.probabilities.at("neutral"), 1.0);
        EXPECT_EQ(analysis.behavior, "unknown");
        EXPECT_EQ(analysis.tone, "neutral");
    }
    EXPECT_EQ(emotion->sync_calls.load(), async ? 0 : 2);
    EXPECT_EQ(emotion->async_calls.load(), async ? 2 : 0);
    auto after = sessions.GetSessionSnapshot(kSession).value().emotion_state;
    EXPECT_EQ(after.turn_count, before.turn_count);
    EXPECT_EQ(after.valence, before.valence);
    EXPECT_EQ(after.arousal, before.arousal);
    EXPECT_EQ(after.prev_valence, before.prev_valence);
    EXPECT_EQ(after.last_emotion, before.last_emotion);
    EXPECT_EQ(after.sustained_label, before.sustained_label);
    EXPECT_EQ(after.sustained_turns, before.sustained_turns);

    // 恢复分析后，回复侧的 provider 错误仍传给调用方，失败回合不提交。
    auto failed = submit(true);
    ASSERT_FALSE(failed.ok());
    EXPECT_EQ(failed.status().code(), core::ErrorCode::Unavailable);
    EXPECT_EQ(emotion->sync_calls.load(), async ? 0 : 4);
    EXPECT_EQ(emotion->async_calls.load(), async ? 4 : 0);
    EXPECT_EQ(sessions.GetSessionSnapshot(kSession).value().recent_turn_count, 2u);
    // 回调已交付时工作线程仍可能在收尾，先排空线程池再析构 Runtime 与 Session。
    runtime.Shutdown();
    sessions.Shutdown();
    io.Shutdown(true);
    compute.Shutdown(true);
}

INSTANTIATE_TEST_SUITE_P(SyncAsyncStreaming, PersonaInteractionEmotionTest,
    testing::Values(EmotionTurnMode::Sync, EmotionTurnMode::Async, EmotionTurnMode::Stream));

class RequiredLookupPolicy final : public skill::ISkillToolPolicy {
public:
    core::Status Authorize(const skill::SkillToolCallContext&, const skill::SkillCall&,
        const skill::SkillManifest&) const override {
        return deny ? core::Status::Error(core::ErrorCode::PermissionDenied, "lookup denied") : core::Status::Ok();
    }
    core::Status ValidateResult(const skill::SkillToolCallContext&, const skill::SkillCall&,
        const skill::SkillManifest&, const skill::SkillResult&) const override { return core::Status::Ok(); }
    core::Result<std::vector<skill::SkillToolRequirement>> RequiredTools(
        const skill::SkillToolCallContext&) const override {
        return std::vector<skill::SkillToolRequirement>{{kSkill, "1.0.0"}};
    }
    core::Result<std::string> BindPrefetchArguments(const skill::SkillToolCallContext&,
        const skill::SkillManifest&, std::string_view) const override { return std::string("{}"); }
    bool deny = false;
};

class RecordingObserver final : public persona::IPersonaRuntimeObserver {
public:
    void PromptReady(const persona::LlmCallObservation& item) const override {
        std::lock_guard lock(mutex);
        prompts.push_back(item);
    }
    void LlmCompleted(const persona::LlmCallObservation& item) const override {
        std::lock_guard lock(mutex);
        calls.push_back(item);
    }
    void TurnCompleted(const persona::LlmCallObservation& item) const override {
        std::lock_guard lock(mutex);
        turns.push_back(item);
    }
    mutable std::mutex mutex;
    mutable std::vector<persona::LlmCallObservation> prompts;
    mutable std::vector<persona::LlmCallObservation> calls;
    mutable std::vector<persona::LlmCallObservation> turns;
};

// 同步、异步、流式复用同一验收，断言实际请求、执行次数与终态提交。
class RequiredToolRuntimeTest : public testing::TestWithParam<int> {};
TEST_P(RequiredToolRuntimeTest, PrefetchRunsBeforeFirstGenerationWithoutModelToolChoice) {
    Harness harness(true);
    harness.llm_client->skip_tools = true;
    auto options = harness.Options();
    options.runtime.skill_tool_policy = std::make_shared<RequiredLookupPolicy>();
    auto dependencies = harness.Dependencies(GetParam() != 0);
    dependencies.tool_memory_provider.reset(); // Always 不依赖召回，必需项也独立于 top_k。
    gateway::PersonaGatewayServer server(options, dependencies);
    ASSERT_TRUE(server.Start().ok());
    CreateSession(server);
    gateway::ChatGatewayRequest request;
    request.session_id = kSession;
    request.authenticated_user_uuid = kUser;
    request.trace_id = "prefetch-test";
    request.message = "arbitrary text";
    request.stream = GetParam() == 2;
    request.event_sink = [](const auto&) { return core::Status::Ok(); };
    std::promise<core::Result<gateway::ChatGatewayResponse>> promise;
    auto future = promise.get_future();
    ASSERT_TRUE(server.service().SubmitChat(request, [&](auto result) { promise.set_value(std::move(result)); }).ok());
    ASSERT_EQ(future.wait_for(std::chrono::seconds(3)), std::future_status::ready);
    auto result = future.get();
    ASSERT_TRUE(result.ok()) << result.status().message();
    EXPECT_EQ(harness.executor->starts, 1);
    const auto requests = harness.llm_client->Requests();
    ASSERT_EQ(requests.size(), 1u);
    ASSERT_EQ(requests[0].tools.size(), 1u);
    EXPECT_EQ(requests[0].tools[0].name, "test_lookup");
    EXPECT_EQ(requests[0].tool_choice, "auto");
    ASSERT_EQ(requests[0].messages.back().role, llm::ChatRole::Tool);
    EXPECT_NE(requests[0].messages.back().content.find("verified"), std::string::npos);
    EXPECT_EQ(harness.memory->admissions, 1);
}

TEST_P(RequiredToolRuntimeTest, MissingRequiredCallFailsWithoutCommitOrLeakingStreamingText) {
    Harness harness;
    harness.llm_client->skip_tools = true;
    auto options = harness.Options();
    options.runtime.skill_tool_policy = std::make_shared<RequiredLookupPolicy>();
    auto observer = std::make_shared<RecordingObserver>();
    options.runtime.observer = observer;
    gateway::PersonaGatewayServer server(options, harness.Dependencies(GetParam() != 0));
    ASSERT_TRUE(server.Start().ok());
    CreateSession(server);
    gateway::ChatGatewayRequest request;
    request.session_id = kSession;
    request.authenticated_user_uuid = kUser;
    request.trace_id = "required-missing";
    request.message = "lookup";
    request.stream = GetParam() == 2;
    std::string text;
    request.event_sink = [&](const auto& event) {
        if (event.kind == llm::LlmStreamEventKind::TextDelta) text += event.text;
        return core::Status::Ok();
    };
    std::promise<core::Result<gateway::ChatGatewayResponse>> promise;
    auto future = promise.get_future();
    ASSERT_TRUE(server.service().SubmitChat(request, [&](auto result) { promise.set_value(std::move(result)); }).ok());
    ASSERT_EQ(future.wait_for(std::chrono::seconds(3)), std::future_status::ready);
    EXPECT_EQ(future.get().status().code(), core::ErrorCode::FailedPrecondition);
    EXPECT_EQ(harness.memory->admissions, 0);
    EXPECT_EQ(harness.executor->starts, 0);
    EXPECT_TRUE(text.empty());
    EXPECT_EQ(server.sessions().GetSessionSnapshot(kSession).value().recent_turn_count, 0u);
    ASSERT_EQ(observer->turns.size(), 1u);
    EXPECT_EQ(observer->turns.back().status.code(), core::ErrorCode::FailedPrecondition);
    EXPECT_TRUE(observer->turns.back().satisfied_tools.empty());
    EXPECT_EQ(observer->turns.back().required_tools, std::vector<std::string>{"test_lookup"});
    ASSERT_EQ(harness.llm_client->Requests().size(), 1u);
    EXPECT_EQ(harness.llm_client->Requests()[0].tool_choice, "required");
}

TEST_P(RequiredToolRuntimeTest, RequiredUsesProtocolConstraintThenReleasesFollowUp) {
    Harness harness;
    auto options = harness.Options();
    options.runtime.skill_tool_policy = std::make_shared<RequiredLookupPolicy>();
    gateway::PersonaGatewayServer server(options, harness.Dependencies(GetParam() != 0));
    ASSERT_TRUE(server.Start().ok());
    CreateSession(server);
    gateway::ChatGatewayRequest request;
    request.session_id = kSession;
    request.authenticated_user_uuid = kUser;
    request.trace_id = "required-protocol";
    request.message = "lookup";
    request.stream = GetParam() == 2;
    request.event_sink = [](const auto&) { return core::Status::Ok(); };
    std::promise<core::Result<gateway::ChatGatewayResponse>> promise;
    auto future = promise.get_future();
    ASSERT_TRUE(server.service().SubmitChat(request, [&](auto result) { promise.set_value(std::move(result)); }).ok());
    ASSERT_EQ(future.wait_for(std::chrono::seconds(3)), std::future_status::ready);
    auto result = future.get();
    ASSERT_TRUE(result.ok()) << result.status().message();
    const auto requests = harness.llm_client->Requests();
    ASSERT_EQ(requests.size(), 2u);
    EXPECT_EQ(requests[0].tool_choice, "required");
    EXPECT_EQ(requests[1].tool_choice, "auto");
    EXPECT_EQ(harness.executor->starts, 1);
    EXPECT_EQ(harness.memory->admissions, 1);
}

TEST_P(RequiredToolRuntimeTest, DeniedPrefetchNeverExecutesOrGenerates) {
    Harness harness(true);
    auto policy = std::make_shared<RequiredLookupPolicy>();
    policy->deny = true;
    auto options = harness.Options();
    options.runtime.skill_tool_policy = policy;
    gateway::PersonaGatewayServer server(options, harness.Dependencies(GetParam() != 0));
    ASSERT_TRUE(server.Start().ok());
    CreateSession(server);
    gateway::ChatGatewayRequest request;
    request.session_id = kSession;
    request.authenticated_user_uuid = kUser;
    request.message = "lookup";
    request.stream = GetParam() == 2;
    request.event_sink = [](const auto&) { return core::Status::Ok(); };
    std::promise<core::Result<gateway::ChatGatewayResponse>> done;
    auto future = done.get_future();
    ASSERT_TRUE(server.service().SubmitChat(request, [&](auto result) { done.set_value(std::move(result)); }).ok());
    ASSERT_EQ(future.wait_for(std::chrono::seconds(3)), std::future_status::ready);
    EXPECT_EQ(future.get().status().code(), core::ErrorCode::PermissionDenied);
    EXPECT_TRUE(harness.llm_client->Requests().empty());
    EXPECT_EQ(harness.executor->starts, 0);
    EXPECT_EQ(harness.memory->admissions, 0);
}

TEST_P(RequiredToolRuntimeTest, RequiredExecutionFailureStopsBeforeFollowUpAndCommit) {
    Harness harness;
    auto options = harness.Options();
    options.runtime.skill_tool_policy = std::make_shared<RequiredLookupPolicy>();
    auto observer = std::make_shared<RecordingObserver>();
    options.runtime.observer = observer;
    auto dependencies = harness.Dependencies(GetParam() != 0);
    dependencies.skill_executor_factory = std::make_shared<skill::InMemorySkillExecutorFactory>();
    gateway::PersonaGatewayServer server(options, dependencies);
    ASSERT_TRUE(server.Start().ok());
    CreateSession(server);
    gateway::ChatGatewayRequest request;
    request.session_id = kSession;
    request.authenticated_user_uuid = kUser;
    request.message = "lookup";
    request.stream = GetParam() == 2;
    request.event_sink = [](const auto&) { return core::Status::Ok(); };
    std::promise<core::Result<gateway::ChatGatewayResponse>> done;
    auto future = done.get_future();
    ASSERT_TRUE(server.service().SubmitChat(request, [&](auto result) { done.set_value(std::move(result)); }).ok());
    ASSERT_EQ(future.wait_for(std::chrono::seconds(3)), std::future_status::ready);
    EXPECT_FALSE(future.get().ok());
    EXPECT_EQ(harness.llm_client->Requests().size(), 1u);
    EXPECT_EQ(harness.memory->admissions, 0);
    EXPECT_EQ(server.sessions().GetSessionSnapshot(kSession).value().recent_turn_count, 0u);
    ASSERT_EQ(observer->calls.size(), 1u);
    ASSERT_EQ(observer->prompts.size(), 1u);
    EXPECT_GT(observer->calls[0].max_tokens, 0);
    EXPECT_FALSE(observer->calls[0].required_tools.empty());
    if (GetParam() != 2) EXPECT_EQ(observer->calls[0].total_tokens, 14);
    ASSERT_EQ(observer->turns.size(), 1u);
    EXPECT_FALSE(observer->turns[0].status.ok());
    if (GetParam() != 2) EXPECT_EQ(observer->turns[0].total_tokens, 14);
}
INSTANTIATE_TEST_SUITE_P(ExecutionPaths, RequiredToolRuntimeTest, testing::Values(0, 1, 2));

TEST_P(RequiredToolRuntimeTest, RecallFailureRetainsAlwaysAndReportsDegradedReason) {
    class UnavailableRecall final : public persona::IToolMemoryProvider {
    public:
        core::Result<persona::ToolMemoryContext> Query(const persona::ToolMemoryQuery&) override {
            return core::Status::Error(core::ErrorCode::Unavailable, "recall offline");
        }
    };
    Harness harness(true);
    harness.llm_client->skip_tools = true;
    auto options = harness.Options();
    options.runtime.skill_tool_policy = std::make_shared<RequiredLookupPolicy>();
    auto observer = std::make_shared<RecordingObserver>();
    options.runtime.observer = observer;
    auto dependencies = harness.Dependencies(GetParam() != 0);
    dependencies.tool_memory_provider = std::make_shared<UnavailableRecall>();
    gateway::PersonaGatewayServer server(options, dependencies);
    ASSERT_TRUE(server.Start().ok());
    CreateSession(server);
    gateway::ChatGatewayRequest request;
    request.session_id = kSession;
    request.authenticated_user_uuid = kUser;
    request.message = "irrelevant text";
    request.stream = GetParam() == 2;
    request.event_sink = [](const auto&) { return core::Status::Ok(); };
    std::promise<bool> done;
    auto future = done.get_future();
    ASSERT_TRUE(server.service().SubmitChat(request, [&](auto result) { done.set_value(result.ok()); }).ok());
    ASSERT_EQ(future.wait_for(std::chrono::seconds(3)), std::future_status::ready);
    ASSERT_TRUE(future.get());
    const auto requests = harness.llm_client->Requests();
    ASSERT_EQ(requests.size(), 1u);
    ASSERT_EQ(requests[0].tools.size(), 1u);
    EXPECT_NE(requests[0].messages[0].content.find("test_lookup"), std::string::npos);
    ASSERT_EQ(observer->prompts.size(), 1u);
    EXPECT_EQ(observer->prompts[0].degraded_reasons, std::vector<std::string>{"recall_unavailable"});
    EXPECT_EQ(harness.executor->starts, 1);
}

TEST_P(RequiredToolRuntimeTest, RequiredContextAndResultBudgetsFailWithSourceDiagnostics) {
    for (const int mode : {0, 1, 2}) {
        Harness harness(true);
        auto options = harness.Options();
        options.runtime.skill_tool_policy = std::make_shared<RequiredLookupPolicy>();
        auto observer = std::make_shared<RecordingObserver>();
        options.runtime.observer = observer;
        if (mode == 1) options.runtime.max_tool_result_bytes = 8;
        else if (mode == 0) options.runtime.context_budgets[static_cast<std::size_t>(persona::ContextSource::L4)].max_bytes = 1;
        else options.runtime.max_prompt_characters = 1;
        gateway::PersonaGatewayServer server(options, harness.Dependencies(GetParam() != 0));
        ASSERT_TRUE(server.Start().ok());
        CreateSession(server);
        gateway::ChatGatewayRequest request;
        request.session_id = kSession;
        request.authenticated_user_uuid = kUser;
        request.message = "lookup";
        request.stream = GetParam() == 2;
        request.event_sink = [](const auto&) { return core::Status::Ok(); };
        std::promise<core::Status> done;
        auto future = done.get_future();
        ASSERT_TRUE(server.service().SubmitChat(request, [&](auto result) { done.set_value(result.status()); }).ok());
        ASSERT_EQ(future.wait_for(std::chrono::seconds(3)), std::future_status::ready);
        const auto status = future.get();
        EXPECT_EQ(status.code(), core::ErrorCode::ResourceExhausted);
        EXPECT_NE(status.message().find(mode == 1 ? "tool_result" : mode == 0 ? "L4" : "prompt"), std::string::npos);
        EXPECT_TRUE(harness.llm_client->Requests().empty());
        EXPECT_EQ(harness.memory->admissions, 0);
        ASSERT_EQ(observer->turns.size(), 1u);
        EXPECT_GT(observer->turns[0].context.input_bytes[static_cast<std::size_t>(persona::ContextSource::L4)], 0u);
    }
}

TEST_P(RequiredToolRuntimeTest, BoundedModelRoundsAllowRewriteAndStopAtConfiguredLimit) {
    for (const std::size_t limit : {1U, 2U}) {
        Harness harness;
        harness.llm_client->tool_rounds = 2;
        auto options = harness.Options();
        options.runtime.max_model_tool_rounds = limit;
        gateway::PersonaGatewayServer server(options, harness.Dependencies(GetParam() != 0));
        ASSERT_TRUE(server.Start().ok());
        CreateSession(server);
        gateway::ChatGatewayRequest request;
        request.session_id = kSession;
        request.authenticated_user_uuid = kUser;
        request.message = "rewrite lookup";
        request.stream = GetParam() == 2;
        std::string text;
        request.event_sink = [&](const auto& event) {
            if (event.kind == llm::LlmStreamEventKind::TextDelta) text += event.text;
            return core::Status::Ok();
        };
        std::promise<core::Status> completed;
        auto future = completed.get_future();
        ASSERT_TRUE(server.service().SubmitChat(request, [&](auto result) { completed.set_value(result.status()); }).ok());
        ASSERT_EQ(future.wait_for(std::chrono::seconds(3)), std::future_status::ready);
        const auto status = future.get();
        EXPECT_EQ(status.ok(), limit == 2);
        EXPECT_EQ(harness.executor->starts, limit);
        EXPECT_EQ(harness.llm_client->Requests().size(), limit + 1);
        EXPECT_EQ(harness.memory->admissions, limit == 2 ? 1 : 0);
        if (request.stream) EXPECT_EQ(text, limit == 2 ? "grounded final reply" : "");
    }
}

TEST(GatewayToolCallingShutdownTest, HangingToolCancelsAndLateResultDoesNotReenterRuntime) {
    class HangingExecutor final : public skill::ISkillExecutor {
    public:
        core::Result<persona::SkillSessionSnapshot> Start(const skill::SkillExecutionRequest&,
            skill::SkillExecutionCallbacks callbacks) override {
            result = std::move(callbacks.on_result);
            started.set_value();
            return persona::SkillSessionSnapshot{};
        }
        core::Status Cancel(std::string_view) override { ++cancelled; return core::Status::Ok(); }
        std::promise<void> started;
        std::function<void(skill::SkillResult)> result;
        std::atomic<int> cancelled{0};
    };
    Harness harness;
    auto executor = std::make_shared<HangingExecutor>();
    auto started = executor->started.get_future();
    auto factory = std::make_shared<skill::InMemorySkillExecutorFactory>();
    ASSERT_TRUE(factory->RegisterReference("native", kSkill, executor).ok());
    auto dependencies = harness.Dependencies(true);
    dependencies.skill_executor_factory = factory;
    gateway::PersonaGatewayServer server(harness.Options(), dependencies);
    ASSERT_TRUE(server.Start().ok());
    CreateSession(server);
    gateway::ChatGatewayRequest request;
    request.session_id = kSession;
    request.authenticated_user_uuid = kUser;
    request.message = "lookup";
    std::promise<core::ErrorCode> completed;
    auto future = completed.get_future();
    std::atomic<int> callbacks{0};
    ASSERT_TRUE(server.service().SubmitChat(request, [&](auto result) {
        if (callbacks.fetch_add(1) == 0) completed.set_value(result.status().code());
    }).ok());
    ASSERT_EQ(started.wait_for(std::chrono::seconds(3)), std::future_status::ready);
    server.Stop();
    ASSERT_EQ(future.wait_for(std::chrono::seconds(3)), std::future_status::ready);
    EXPECT_EQ(future.get(), core::ErrorCode::Cancelled);
    EXPECT_EQ(executor->cancelled, 1);
    executor->result(skill::SkillResult{});
    EXPECT_EQ(callbacks, 1);
}

}
