#pragma once
#include "autodiff.hpp"
#include <random>

class ADLinear {
  public:
    // Weights are drawn from gen, so the same seed gives the same layer
    ADLinear(int input_dim, int output_dim, std::mt19937 &gen);
    // Seeds its own generator from std::random_device
    ADLinear(int input_dim, int output_dim);
    std::shared_ptr<ADTensor> forward(const std::shared_ptr<ADTensor> &x) const;

  private:
    std::shared_ptr<ADTensor> W; // [output_dim x input_dim]
    std::shared_ptr<ADTensor> b; // [output_dim x 1]
    // Cached ones tensor for bias broadcast
    mutable Tensor cached_ones_row{1, 1};
    mutable int cached_seq_len = -1;
};