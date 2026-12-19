#pragma once

#include "result.h"
#include "sqlite/sqlite_connection_pool.h"
#include "sqlite/sqlite_migration.h"

#include <cstdint>
#include <chrono>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <functional>
#include <vector>
#include <concepts>
#include <type_traits>

namespace agent::semantic_cache {

struct L0SessionKey {
    std::string tenant_id = "default";
    std::string user_id;
    std::string session_id;

    bool operator==(const L0SessionKey&) const = default;
};

struct L0SessionKeyHash {
    std::size_t operator()(const L0SessionKey& key) const noexcept;
};

/// 构造 L0 v2 Redis batch key。timestamp 必须是 Unix 毫秒。
std::string BuildL0BatchKey(const L0SessionKey& key, std::int64_t timestamp_ms);

/// 构造当前 Session 的 L0 v2 Redis SCAN pattern。
std::string BuildL0BatchScanPattern(const L0SessionKey& key);

/// 构造 tenant/user 下所有 Session 的 L0 v2 Redis SCAN pattern。
std::string BuildL0OwnerBatchScanPattern(
    std::string_view tenant_id,
    std::string_view user_id);

struct L0ActiveBatchState {
    std::int64_t timestamp = 0;
    std::size_t count = 0;
};

struct L0BatchId {
    L0SessionKey key;
    std::int64_t timestamp;
    bool active;
};

class IL0SessionBatchMetadataStore {
public:
    virtual ~IL0SessionBatchMetadataStore() = default;

    // 元数据严格以 SessionKey 隔离，不能退化为 user/tenant 级共享状态。
    virtual core::Result<std::optional<L0ActiveBatchState>> LoadActiveBatch(
        const L0SessionKey& key) = 0;

    virtual core::Status SaveActiveBatch(
        const L0SessionKey& key,
        const L0ActiveBatchState& state) = 0;

    virtual core::Status ClearActiveBatch(
        const L0SessionKey& key) = 0;

    virtual core::Result<std::vector<std::int64_t>> LoadTimestampIndex(
        const L0SessionKey& key) = 0;

    virtual core::Status ReplaceTimestampIndex(
        const L0SessionKey& key,
        std::span<const std::int64_t> timestamps) = 0;

    // 扩展接口保留旧元数据提供方的源兼容性；跨会话限额需要 owner 枚举能力。
    virtual core::Result<std::vector<L0BatchId>> ListOwnerBatches(const L0SessionKey&) {
        return core::Status::Error(core::ErrorCode::Unimplemented, "owner batch listing unavailable");
    }
    virtual core::Status DeleteBatch(const L0SessionKey& key, std::int64_t timestamp);
};

template <typename Provider>
concept L0SessionMetadataProvider =
    std::derived_from<std::remove_cvref_t<Provider>, IL0SessionBatchMetadataStore>;

template <L0SessionMetadataProvider Provider>
core::Status EnsureL0MetadataReady(Provider& provider) {
    if constexpr (requires { provider.EnsureSchema(); }) {
        return provider.EnsureSchema();
    }
    return core::Status::Ok();
}

class SqliteL0SessionBatchMetadataStore final
    : public IL0SessionBatchMetadataStore,
      public storage::sqlite::ISqliteMigrationSource {
public:
    explicit SqliteL0SessionBatchMetadataStore(
        std::shared_ptr<storage::sqlite::SqliteConnectionPool> pool);

    core::Status EnsureSchema();

    core::Result<std::optional<L0ActiveBatchState>> LoadActiveBatch(
        const L0SessionKey& key) override;
    core::Status SaveActiveBatch(
        const L0SessionKey& key,
        const L0ActiveBatchState& state) override;
    core::Status ClearActiveBatch(const L0SessionKey& key) override;
    core::Result<std::vector<std::int64_t>> LoadTimestampIndex(
        const L0SessionKey& key) override;
    core::Status ReplaceTimestampIndex(
        const L0SessionKey& key,
        std::span<const std::int64_t> timestamps) override;
    core::Result<std::vector<L0BatchId>> ListOwnerBatches(const L0SessionKey& key) override;
    core::Status DeleteBatch(const L0SessionKey& key, std::int64_t timestamp) override;

    std::string_view MigrationNamespace() const noexcept override;
    std::span<const storage::sqlite::SqliteMigrationStep>
    MigrationSteps() const noexcept override;

private:
    std::shared_ptr<storage::sqlite::SqliteConnectionPool> pool_;
};

}
