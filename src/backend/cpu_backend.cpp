#include "backend/cpu_backend.h"
#include <algorithm>
#include <cmath>
#include <cstring>

static void sgemm_f32(bool ta, bool tb, int m, int n, int k,
                      float alpha, const float* a, int lda,
                      const float* b, int ldb,
                      float beta, float* c, int ldc) {
  cblas_sgemm(CblasRowMajor,
              ta ? CblasTrans : CblasNoTrans,
              tb ? CblasTrans : CblasNoTrans,
              m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

Tensor CPUBackend::matmul(const Tensor& a, const Tensor& b) {
  assert(a.dtype() == DType::F32 && b.dtype() == DType::F32);
  assert(a.shape().size() == 2 && b.shape().size() == 2);
  assert(a.shape()[1] == b.shape()[0]);

  size_t M = a.shape()[0];
  size_t K = a.shape()[1];
  size_t N = b.shape()[1];

  Tensor c(DType::F32, {M, N});

  sgemm_f32(false, false, (int)M, (int)N, (int)K, 1.0f,
            a.data_f32(), (int)K,
            b.data_f32(), (int)N,
            0.0f, c.data_f32(), (int)N);

  return c;
}

Tensor CPUBackend::rope(const Tensor& x, uint32_t pos, uint32_t head_dim) {
  assert(x.dtype() == DType::F32);
  Tensor out = x.clone();
  size_t seq_len = x.shape().size() >= 2 ? x.shape()[x.shape().size() - 2] : 1;
  size_t half = head_dim / 2;

  float* data = out.data_f32();
  size_t total = out.numel();

  for (size_t idx = 0; idx < total; idx += head_dim) {
    uint32_t token_pos = pos;
    for (uint32_t j = 0; j < half; ++j) {
      float theta = (float)j / (float)head_dim;
      float inv_freq = 1.0f / std::pow(10000.0f, theta);
      float angle = (float)token_pos * inv_freq;
      float cos_a = std::cos(angle);
      float sin_a = std::sin(angle);

      float x0 = data[idx + j];
      float x1 = data[idx + j + half];
      data[idx + j] = x0 * cos_a - x1 * sin_a;
      data[idx + j + half] = x0 * sin_a + x1 * cos_a;
    }
  }
  return out;
}

void CPUBackend::softmax_inplace(Tensor& x) {
  assert(x.dtype() == DType::F32);
  assert(x.shape().size() >= 1);
  size_t outer = x.numel() / x.shape().back();
  size_t dim = x.shape().back();

  float* data = x.data_f32();
  for (size_t i = 0; i < outer; ++i) {
    float* row = data + i * dim;
    float max_val = *std::max_element(row, row + dim);
    float sum = 0.0f;
    for (size_t j = 0; j < dim; ++j) {
      row[j] = std::exp(row[j] - max_val);
      sum += row[j];
    }
    float inv_sum = 1.0f / sum;
    for (size_t j = 0; j < dim; ++j) row[j] *= inv_sum;
  }
}

Tensor CPUBackend::rms_norm(const Tensor& x, const Tensor& weight, float eps) {
  assert(x.dtype() == DType::F32 && weight.dtype() == DType::F32);
  Tensor out = x.clone();
  size_t dim = x.shape().back();
  size_t outer = x.numel() / dim;

  const float* w = weight.data_f32();
  float* data = out.data_f32();

  for (size_t i = 0; i < outer; ++i) {
    float* row = data + i * dim;
    float ss = 0.0f;
    for (size_t j = 0; j < dim; ++j) ss += row[j] * row[j];
    float rms = std::sqrt(ss / dim + eps);
    float inv_rms = 1.0f / rms;
    for (size_t j = 0; j < dim; ++j) row[j] = row[j] * inv_rms * w[j];
  }
  return out;
}

Tensor CPUBackend::silu_mul(const Tensor& gate, const Tensor& up) {
  assert(gate.dtype() == DType::F32 && up.dtype() == DType::F32);
  assert(gate.numel() == up.numel());
  Tensor out(DType::F32, gate.shape());
  size_t n = gate.numel();
  const float* g = gate.data_f32();
  const float* u = up.data_f32();
  float* d = out.data_f32();
  for (size_t i = 0; i < n; ++i) {
    float sig = 1.0f / (1.0f + std::exp(-g[i]));
    d[i] = g[i] * sig * u[i];
  }
  return out;
}

Tensor CPUBackend::add(const Tensor& a, const Tensor& b) {
  assert(a.numel() == b.numel());
  Tensor out = a.clone();
  size_t n = a.numel();
  const float* bd = b.data_f32();
  float* od = out.data_f32();
  for (size_t i = 0; i < n; ++i) od[i] += bd[i];
  return out;
}

Tensor CPUBackend::dot_product_attention(const Tensor& q, const Tensor& k,
                                          const Tensor& v, const Tensor* mask) {
  assert(q.shape().size() == 3 && k.shape().size() == 3 && v.shape().size() == 3);
  size_t batch = q.shape()[0];
  size_t q_len = q.shape()[1];
  size_t kv_len = k.shape()[1];
  size_t head_dim = q.shape()[2];

  Tensor scores(DType::F32, {batch, q_len, kv_len});
  float* sd = scores.data_f32();

  const float* qd = q.data_f32();
  const float* kd = k.data_f32();

  for (size_t b = 0; b < batch; ++b) {
    for (size_t qi = 0; qi < q_len; ++qi) {
      for (size_t ki = 0; ki < kv_len; ++ki) {
        float sum = 0.0f;
        for (size_t d = 0; d < head_dim; ++d) {
          sum += qd[b * q_len * head_dim + qi * head_dim + d] *
                 kd[b * kv_len * head_dim + ki * head_dim + d];
        }
        sd[b * q_len * kv_len + qi * kv_len + ki] = sum / std::sqrt((float)head_dim);
      }
    }
  }

  if (mask) {
    const float* md = mask->data_f32();
    for (size_t i = 0; i < scores.numel(); ++i) sd[i] += md[i];
  }

  softmax_inplace(scores);

  Tensor out(DType::F32, {batch, q_len, head_dim});
  const float* vd = v.data_f32();
  float* od = out.data_f32();
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
              (int)(batch * q_len), (int)head_dim, (int)kv_len,
              1.0f, sd, (int)kv_len,
              vd, (int)head_dim,
              0.0f, od, (int)head_dim);

  return out;
}

Tensor CPUBackend::attention(const Tensor& q, const Tensor& k,
                             const Tensor& v, const Tensor* mask) {
  return dot_product_attention(q, k, v, mask);
}

Tensor CPUBackend::fused_qk_v_attention(const Tensor& q, const Tensor& k,
                                         const Tensor& v) {
  return dot_product_attention(q, k, v, nullptr);
}
