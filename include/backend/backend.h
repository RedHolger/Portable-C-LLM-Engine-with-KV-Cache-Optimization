#pragma once
#include "core/tensor.h"
#include "core/config.h"
#include <memory>
#include <string>

enum class BackendType {
  CPU,
  Metal
};

class Backend {
public:
  virtual ~Backend() = default;
  virtual BackendType type() const = 0;
  virtual std::string name() const = 0;

  virtual Tensor matmul(const Tensor& a, const Tensor& b) = 0;
  virtual Tensor rope(const Tensor& x, uint32_t pos, uint32_t head_dim) = 0;
  virtual void softmax_inplace(Tensor& x) = 0;
  virtual Tensor rms_norm(const Tensor& x, const Tensor& weight, float eps) = 0;
  virtual Tensor silu_mul(const Tensor& gate, const Tensor& up) = 0;
  virtual Tensor add(const Tensor& a, const Tensor& b) = 0;
  virtual Tensor attention(const Tensor& q, const Tensor& k, const Tensor& v,
                           const Tensor* mask = nullptr) = 0;
  virtual Tensor fused_qk_v_attention(const Tensor& q, const Tensor& k, const Tensor& v) = 0;

  virtual bool is_available() const = 0;
};

std::unique_ptr<Backend> create_backend(BackendType type);
