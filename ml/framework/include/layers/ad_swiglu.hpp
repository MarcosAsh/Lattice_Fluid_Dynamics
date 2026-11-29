#pragma once
#include "autodiff.hpp"
#include <random>

// SwiGLU Feed-Forward Network as used in LLaMA / DeepSeek
// Replaces GELU FFN with gated linear unit: SwiGLU(x) = (Swish(xW1) * xV) W2
// where Swish(x) = x * sigmoid(x)
class ADSwiGLU {
  public:
    // Weights are drawn from gen, so the same seed gives the same layer
    ADSwiGLU(int embed_dim, int hidden_dim, std::mt19937 &gen);
    // Seeds its own generator from std::random_device
    ADSwiGLU(int embed_dim, int hidden_dim);
    std::shared_ptr<ADTensor> forward(const std::shared_ptr<ADTensor> &x);

  private:
    std::shared_ptr<ADTensor>
        W_gate; // [hidden_dim x embed_dim] - gate projection
    std::shared_ptr<ADTensor> W_up; // [hidden_dim x embed_dim] - up projection
    std::shared_ptr<ADTensor>
        W_down; // [embed_dim x hidden_dim] - down projection
};
