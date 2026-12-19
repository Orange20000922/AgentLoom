#pragma once

#include "hf_tokenizer.h"
#include "onnx_text_embedding_model.h"
#include "result.h"

#include <functional>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace vector {

struct EmbeddingPipelineOptions {
    EncodeOptions tokenizer_options;
};

// 文本级扩展点：远程推理在服务端分词，调用方不需要本地模型文件。
class IEmbeddingBatchProvider {
public:
    using Completion = std::function<void(core::Result<EmbeddingBatch>)>;
    virtual ~IEmbeddingBatchProvider() = default;
    // 本地模型在 compute 池内同步完成；远程实现复制输入后挂起，完成时恰好回调一次。
    virtual void StartBatch(std::span<const std::string_view> texts, Completion done) const {
        done(EncodeBatch(texts));
    }
    virtual core::Result<EmbeddingBatch> EncodeBatch(std::span<const std::string_view> texts) const = 0;
};

class ITextEmbeddingModel : public IEmbeddingBatchProvider {
public:
    virtual std::size_t Dimension() const noexcept = 0;
    virtual PoolingStrategy Pooling() const noexcept = 0;
    virtual bool Normalized() const noexcept = 0;
};

class EmbeddingPipeline {
public:
    explicit EmbeddingPipeline(std::shared_ptr<ITextEmbeddingModel> remote) : remote_(std::move(remote)) {}
    EmbeddingPipeline(
        std::shared_ptr<HfTokenizer> tokenizer,
        std::shared_ptr<IEmbeddingModel> model,
        EmbeddingPipelineOptions options = {});

    core::Result<std::vector<float>> Encode(std::string_view text) const;
    core::Result<EmbeddingBatch> EncodeBatch(std::span<const std::string_view> texts) const;

    void StartBatch(std::span<const std::string_view> texts, IEmbeddingBatchProvider::Completion done) const {
        if (remote_) remote_->StartBatch(texts, std::move(done));
        else done(EncodeBatch(texts));
    }
    std::size_t Dimension() const noexcept;
    PoolingStrategy Pooling() const noexcept;
    bool Normalized() const noexcept;

private:
    std::shared_ptr<ITextEmbeddingModel> remote_;
    std::shared_ptr<HfTokenizer> tokenizer_;
    std::shared_ptr<IEmbeddingModel> model_;
    EmbeddingPipelineOptions options_;
};

} // namespace vector
