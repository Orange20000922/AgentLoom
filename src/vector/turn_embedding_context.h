#pragma once

#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace vector {
class EmbeddingPipeline;

// 只共享本轮的不可变向量，不缓存分区、权限或检索结果。管线实例同时标识模型、
// 分词器和编码选项；用完整文本作一致性标识，避免摘要碰撞导致误复用。
class TurnEmbeddingContext {
public:
    using Embedding = std::shared_ptr<const std::vector<float>>;
    enum class Slot { UserInput, AgentResponse };

    Embedding Find(const std::shared_ptr<EmbeddingPipeline>& pipeline, std::string_view text,
                   Slot slot = Slot::UserInput) const {
        std::lock_guard lock(mutex_);
        const auto& entry = slot == Slot::UserInput ? user_ : response_;
        if (!pipeline || entry.space.lock() != pipeline || entry.text != text) return {};
        return entry.embedding;
    }

    void Publish(const std::shared_ptr<EmbeddingPipeline>& pipeline, std::string_view text,
                 std::vector<float> values, Slot slot = Slot::UserInput) {
        if (!pipeline || values.empty()) return;
        Entry entry{pipeline, std::string(text),
                    std::make_shared<const std::vector<float>>(std::move(values))};
        std::lock_guard lock(mutex_);
        (slot == Slot::UserInput ? user_ : response_) = std::move(entry);
    }

private:
    struct Entry {
        std::weak_ptr<EmbeddingPipeline> space;
        std::string text;
        Embedding embedding;
    };
    mutable std::mutex mutex_;
    Entry user_;
    Entry response_;
};
}
