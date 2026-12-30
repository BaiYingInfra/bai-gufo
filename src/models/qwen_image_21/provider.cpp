#include <gufo/ext/generated/qwen_image_21_constants.hpp>
#include <gufo/ext/image.hpp>
#include <gufo/ext/registry.hpp>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string_view>
#include <thread>

#include "model.hpp"
#include "probe.hpp"

namespace gufo::models::qwen_image_21 {

#if defined(ENGINE_ENABLE_HIP)
class QwenImage21RunnerImpl : public ext::ImageRunner {
public:
  explicit QwenImage21RunnerImpl(std::unique_ptr<Model> model)
      : model_(std::move(model)) {}

  ~QwenImage21RunnerImpl() override {
    stop_.store(true, std::memory_order_relaxed);
    if (warmup_.joinable())
      warmup_.join();
  }

  void MaybeStartPrewarm() {
    const char* enabled = std::getenv("GUFO_QWEN_PREWARM");
    if (!enabled || !*enabled || std::string_view(enabled) == "0")
      return;
    warmup_ = std::thread([this] { RunWarmup(); });
  }

  ext::ImageResult Generate(
      const ext::ImageRequest& request,
      const ext::CancellationCheck& is_cancelled) override {
    Request req{
        .prompt = ConditionPrompt(request.prompt, request.background),
        .width = request.width,
        .height = request.height,
        .steps = request.steps,
        .seed = request.seed,
        .background = request.background,
        .loras = request.loras,
        .negative_prompt = request.negative_prompt,
        .guidance_scale = request.guidance_scale,
        .init_image = request.init_image,
        .strength = request.strength,
        .mask = request.mask,
    };
    req.images.reserve(request.images.size());
    for (const auto& img : request.images) {
      req.images.push_back(Image{img.width, img.height, img.rgba});
    }
    auto result = model_->Generate(req, is_cancelled);
    return ext::ImageResult{
        .image =
            ext::ImageBuffer{
                .width = result.image.width,
                .height = result.image.height,
                .rgba = std::move(result.image.rgba),
            },
        .metrics =
            ext::ImageMetrics{
                .prompt_ms = result.metrics.prompt_ms,
                .denoise_ms = result.metrics.denoise_ms,
                .vae_ms = result.metrics.vae_ms,
                .total_ms = result.metrics.total_ms,
                .resident_weight_bytes = result.metrics.resident_weight_bytes,
                .steps = result.metrics.steps,
                .lora_ms = result.metrics.lora_ms,
                .guidance_scale = result.metrics.guidance_scale,
            },
    };
  }

  void ValidateRequest(const ext::ImageRequest& request) const override {
    // Refuse a mask that selects no latent token before the request queues.
    // Other sizes are refused by the model's own checks in Generate.
    if (request.mask && request.width > 0 && request.height > 0 &&
        request.width % 16 == 0 && request.height % 16 == 0)
      (void)TokenMask(*request.mask, request.width, request.height);
  }

  std::optional<ext::ImageCapabilities> Capabilities() const override {
    return kCapabilities;
  }

  ext::ImageLoraInfo AddLora(const std::string& name,
                             const std::string& path) override {
    return model_->AddLora(name, path);
  }

  void SetLoraSchedule(const std::string& name,
                       const ext::ImageLoraSchedule& schedule) override {
    model_->SetLoraSchedule(name, schedule);
  }

  std::vector<ext::ImageLora> ActiveLoras() const override {
    return model_->ActiveLoras();
  }

  bool DeviceLost() const override { return model_->DeviceLost(); }

private:
  void RunWarmup() {
    const auto started = std::chrono::steady_clock::now();
    try {
      ext::ImageRequest request;
      request.prompt = "warmup";
      request.width = 256;
      request.height = 256;
      request.seed = 0;
      ext::CancellationCheck cancelled = [this] {
        return stop_.load(std::memory_order_relaxed);
      };
      (void)Generate(request, cancelled);
      const auto ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - started)
                          .count();
      std::fprintf(stderr,
                   "[INFO] [image] event=prewarm status=ok elapsed_ms=%.1f\n",
                   ms);
    } catch (const std::exception& error) {
      std::fprintf(stderr,
                   "[INFO] [image] event=prewarm status=error reason=%s\n",
                   error.what());
    } catch (...) {
      std::fprintf(stderr, "[INFO] [image] event=prewarm status=error\n");
    }
    std::fflush(stderr);
  }

  std::unique_ptr<Model> model_;
  std::atomic<bool> stop_{false};
  std::thread warmup_;
};

std::unique_ptr<ext::ImageRunner> CreateQwenImage21Runner(
    const std::string& model_root, std::string* error) {
  (void)error;
  auto model = std::make_unique<Model>(model_root);
  auto runner = std::make_unique<QwenImage21RunnerImpl>(std::move(model));
  runner->MaybeStartPrewarm();
  return runner;
}
#endif

}  // namespace gufo::models::qwen_image_21

void qwen_image_21_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(
      gufo::ext::generated::extension_qwen_image_21::kProvider_qwen_image_21);
#if defined(ENGINE_ENABLE_HIP)
  using namespace gufo::models::qwen_image_21;
  registry.AddImageProvider({
      .id = "qwen-image-21",
      .probe = &ProbeQwenImage21,
      .resolve = &ResolveQwenImage21Artifacts,
      .create = &CreateQwenImage21Runner,
  });
#endif
}
