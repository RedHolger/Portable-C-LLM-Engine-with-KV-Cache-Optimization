#include "kv_cache/kv_cache.h"
#include "kv_cache/policy.h"
#include "core/config.h"
#include <cassert>
#include <iostream>
#include <cmath>

static int tests_passed = 0;
static int tests_failed = 0;

#define TEST(name, expr) do { \
  if (!(expr)) { \
    std::cerr << "  FAIL: " << name << " (" << #expr << ")\n"; \
    tests_failed++; \
  } else { \
    std::cout << "  PASS: " << name << "\n"; \
    tests_passed++; \
  } \
} while(0)

static void test_basic_store_retrieve() {
  std::cout << "Test: Basic Store & Retrieve\n";
  ModelConfig cfg;
  cfg.num_layers = 2;
  cfg.num_kv_heads = 4;
  cfg.head_dim = 64;
  cfg.kv_cache_capacity = 32;

  FIFOKVCache cache(cfg, EvictionPolicy::FIFO);

  Tensor key(DType::F32, {cfg.num_kv_heads, 1, cfg.head_dim});
  Tensor value(DType::F32, {cfg.num_kv_heads, 1, cfg.head_dim});
  key.fill(1.0f);
  value.fill(2.0f);

  cache.store(0, 0, key, value);
  TEST("size after 1 store", cache.size() == 1);

  Tensor k_out(DType::F32, {cfg.num_kv_heads, 1, cfg.head_dim});
  Tensor v_out(DType::F32, {cfg.num_kv_heads, 1, cfg.head_dim});
  bool found = cache.retrieve(0, 0, k_out, v_out);
  TEST("retrieve token 0 layer 0", found);
  TEST("key value correct", std::abs(k_out.data_f32()[0] - 1.0f) < 1e-5);
  TEST("value value correct", std::abs(v_out.data_f32()[0] - 2.0f) < 1e-5);

  bool not_found = cache.retrieve(0, 999, k_out, v_out);
  TEST("retrieve nonexistent", !not_found);

  bool wrong_layer = cache.retrieve(1, 0, k_out, v_out);
  TEST("wrong layer miss", !wrong_layer);

  cache.clear();
  TEST("clear resets size", cache.size() == 0);
}

static void test_fifo_eviction() {
  std::cout << "Test: FIFO Eviction\n";
  ModelConfig cfg;
  cfg.num_layers = 1;
  cfg.num_kv_heads = 2;
  cfg.head_dim = 8;
  cfg.kv_cache_capacity = 4;  // 4 entries total, all in 1 layer

  FIFOKVCache cache(cfg, EvictionPolicy::FIFO);

  for (uint32_t t = 0; t < 6; ++t) {
    Tensor key(DType::F32, {cfg.num_kv_heads, 1, cfg.head_dim});
    Tensor value(DType::F32, {cfg.num_kv_heads, 1, cfg.head_dim});
    key.fill((float)t);
    value.fill((float)t * 10);
    cache.store(0, t, key, value);
  }

  TEST("size capped at capacity", cache.size() <= cfg.kv_cache_capacity);
  TEST("evictions occurred", cache.stats().evictions == 2);

  Tensor k_out(DType::F32, {cfg.num_kv_heads, 1, cfg.head_dim});
  Tensor v_out(DType::F32, {cfg.num_kv_heads, 1, cfg.head_dim});

  bool old_evicted = cache.retrieve(0, 0, k_out, v_out);
  TEST("token 0 evicted (FIFO)", !old_evicted);

  bool recent_present = cache.retrieve(0, 5, k_out, v_out);
  TEST("token 5 present (FIFO)", recent_present);
  TEST("token 5 value correct", k_out.data_f32()[0] == 5.0f);
}

static void test_lru_eviction() {
  std::cout << "Test: LRU Eviction\n";
  ModelConfig cfg;
  cfg.num_layers = 1;
  cfg.num_kv_heads = 2;
  cfg.head_dim = 8;
  cfg.kv_cache_capacity = 4;

  LRUKVCache cache(cfg, EvictionPolicy::LRU);

  for (uint32_t t = 0; t < 4; ++t) {
    Tensor key(DType::F32, {cfg.num_kv_heads, 1, cfg.head_dim});
    Tensor value(DType::F32, {cfg.num_kv_heads, 1, cfg.head_dim});
    key.fill((float)t);
    value.fill((float)t * 10);
    cache.store(0, t, key, value);
  }

  // Access token 1 twice to boost its score
  Tensor k_out(DType::F32, {cfg.num_kv_heads, 1, cfg.head_dim});
  Tensor v_out(DType::F32, {cfg.num_kv_heads, 1, cfg.head_dim});
  cache.retrieve(0, 1, k_out, v_out);
  cache.retrieve(0, 1, k_out, v_out);

  // Store 2 more tokens, forcing evictions (total capacity 4)
  for (uint32_t t = 4; t < 6; ++t) {
    Tensor key(DType::F32, {cfg.num_kv_heads, 1, cfg.head_dim});
    Tensor value(DType::F32, {cfg.num_kv_heads, 1, cfg.head_dim});
    key.fill((float)t);
    value.fill((float)t * 10);
    cache.store(0, t, key, value);
  }

  TEST("evictions occurred", cache.stats().evictions == 2);

  bool least_used_evicted = cache.retrieve(0, 0, k_out, v_out);
  TEST("token 0 (least used after access) evicted", !least_used_evicted);

  bool most_used_present = cache.retrieve(0, 1, k_out, v_out);
  TEST("token 1 (most accessed) present", most_used_present);
}

static void test_keydiff_eviction() {
  std::cout << "Test: KeyDiff Eviction\n";
  ModelConfig cfg;
  cfg.num_layers = 1;
  cfg.num_kv_heads = 1;
  cfg.head_dim = 16;
  cfg.kv_cache_capacity = 4;

  KeyDiffKVCache cache(cfg, EvictionPolicy::KeyDiff);

  // Store tokens with engineered similarities
  for (uint32_t t = 0; t < 6; ++t) {
    Tensor key(DType::F32, {cfg.num_kv_heads, 1, cfg.head_dim});
    Tensor value(DType::F32, {cfg.num_kv_heads, 1, cfg.head_dim});
    float* kd = key.data_f32();
    // Token 0,1,2 are similar (sin of nearby values)
    // Token 3,4,5 are also similar but different group
    for (size_t i = 0; i < cfg.head_dim; ++i) {
      float phase = (t < 3) ? 0.1f : 1.0f;
      kd[i] = std::sin(phase * (float)(t * cfg.head_dim + i));
    }
    value.fill((float)t);
    cache.store(0, t, key, value);
  }

  // KeyDiff evicts tokens most similar to newest (token 5)
  TEST("evictions occurred", cache.stats().evictions == 2);

  // Verify size is within capacity
  Tensor k_out(DType::F32, {cfg.num_kv_heads, 1, cfg.head_dim});
  Tensor v_out(DType::F32, {cfg.num_kv_heads, 1, cfg.head_dim});
  TEST("cache size at capacity", cache.size() <= cfg.kv_cache_capacity);

  // Verify newest token is always present (never evict the ref token)
  bool t5_present = cache.retrieve(0, 5, k_out, v_out);
  TEST("newest token (5) present", t5_present);
}

int main() {
  std::cout << "\nKV Cache Unit Tests\n";
  std::cout << "═══════════════════\n\n";

  test_basic_store_retrieve();
  std::cout << "\n";
  test_fifo_eviction();
  std::cout << "\n";
  test_lru_eviction();
  std::cout << "\n";
  test_keydiff_eviction();

  std::cout << "\n─────────────────────────────────\n";
  std::cout << "  Passed: " << tests_passed << " / " << (tests_passed + tests_failed) << "\n";
  std::cout << "  Failed: " << tests_failed << "\n";

  return tests_failed > 0 ? 1 : 0;
}
