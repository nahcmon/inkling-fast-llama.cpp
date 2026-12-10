#include "llama-moe-cache.h"

#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-model.h"

#include "ggml-cpp.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <chrono>
#include <atomic>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <vector>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace {

// ClassLRU: one LRU list per frequency class, over the experts of a group of layers
// slot_map[il][e] is the slot of expert e of layer il, n_slots or later if not cached, the host slot map tensor
// CRF (combined recency and frequency) = uses of an expert, decayed with a half-life of N tokens, retained across evictions
// class = floor(log2(CRF)), at most n_class - 1; each slot is in the LRU list of the class, as of its last use
// victim: an empty slot, or the least recently used slot of each list not in the current plan() with the max age/2^class
struct moe_cache_lru {
    static constexpr int   n_class  = 8; // floor(log2(1/(1 - 2^(-1/crf_half_life)))) = 7, class of CRF_max for half-life of 128
    static constexpr float crf_half_life = 128.0f; // tokens

    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    int32_t empty    = 0; // slot of the experts that are not cached

    // [n_layer] data of the slot maps, the experts at slot n_slots or later are not cached
    // the experts computed on the CPU read zero slots after the cached ones on the device
    std::vector<int32_t *> slot_map;
    std::vector<int32_t>   key_of;   // [n_slots] key of the expert in the slot, -1 if empty

    // one LRU list per class, the head is the least recently used end
    std::vector<int32_t> prev;    // [n_slots] -1 at the ends
    std::vector<int32_t> next;    // [n_slots]
    int32_t head[n_class];
    int32_t tail[n_class];
    std::vector<int8_t>  list_of; // [n_slots] class list of the slot
    int32_t n_filled = 0;         // slots that hold an expert

    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert] layer clock at the last use, -1 if not used
    std::vector<int64_t> clock;    // [n_layer] tokens seen by the layer (as added by plan() for each ubatch)

    std::vector<uint32_t> seen; // [n_expert] seen[e] == seen_gen if expert e is selected by the current plan()
    uint32_t seen_gen = 0;
    std::vector<uint32_t> prot; // [n_expert] prot[e] == prot_gen if expert e of layer prot_il must keep its slot (prefetch())
    uint32_t prot_gen = 0;
    int32_t  prot_il  = -1;
    std::vector<int32_t> uniq;  // the distinct selected experts
    std::vector<int32_t> misses;
    std::vector<uint64_t> token_zero; // [n_tokens] zero slots used by each token

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots) {
        GGML_ASSERT(n_class == (int) std::log2(1.0f/(1.0f - std::exp2(-1.0f/crf_half_life))) + 1);
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        this->empty    = n_slots;
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        head[0] = 0;
        tail[0] = n_slots - 1;
        list_of.assign(n_slots, 0);
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, -1);
        clock.assign(n_layer, 0);
        seen.assign(n_expert, 0);
        prot.assign(n_expert, 0);
    }

    // move slot s to the most recently used end of list c
    void move(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == tail[from]) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }

        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) {
            next[tail[c]] = s;
        } else {
            head[c] = s;
        }
        tail[c] = s;
        list_of[s] = c;
    }

    // key = index of an expert of a layer in crf and last_use
    int32_t make_key(int32_t il, int32_t e) const { return il*n_expert + e; }
    int32_t key_layer (int32_t key) const { return key / n_expert; }
    int32_t key_expert(int32_t key) const { return key % n_expert; }

    // for a key after use(): its CRF is >= 1, so log2 is >= 0 and the cast is the floor
    int class_of(int32_t key) const {
        return std::min(n_class - 1, (int) std::log2(crf[key]));
    }

    // the CRF of a key, decayed by the time since its last use
    float decayed_crf(int32_t il, int32_t key) const {
        return crf[key]*std::exp2(-(clock[il] - last_use[key])/crf_half_life);
    }

    // an unused key gets 1 because crf[key] is 0 prior to first use
    void use(int32_t il, int32_t key) {
        crf[key]      = decayed_crf(il, key) + 1.0f;
        last_use[key] = clock[il];
    }

    // the experts selected by this plan() must not be evicted, nor the slots this plan() filled already
    bool is_selected(int32_t il, int32_t key) const {
        if (key < 0) {
            return false; // unused slot
        }
        if (key_layer(key) == prot_il && prot[key_expert(key)] == prot_gen) {
            return true;
        }
        if (key_layer(key) != il) {
            return false; // seen is per expert index, an expert of another layer can have the same index
        }
        return seen[key_expert(key)] == seen_gen;
    }

    // the least recently used slot of list c that this plan() does not select, -1 if none
    int32_t candidate(int c, int32_t il) const {
        for (int32_t s = head[c]; s >= 0; s = next[s]) {
            if (!is_selected(il, key_of[s])) {
                return s;
            }
        }
        return -1;
    }

    int32_t victim(int32_t il) const {
        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            const int32_t s = candidate(c, il);
            if (s < 0) {
                continue;
            }
            const int32_t key = key_of[s];
            if (key < 0) {
                return s; // unused slot
            }
            const int64_t age   = clock[key_layer(key)] - last_use[key];
            const double  score = std::ldexp((double) age, -c); // age/2^class
            if (score > res_score) {
                res       = s;
                res_score = score;
            }
        }
        if (res < 0) {
            GGML_ABORT("no MoE cache victim");
        }
        return res;
    }

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    // give slots to the predicted experts of layer il that are not cached, at most max_fill, without using them:
    // their CRF is unchanged and they enter the least valued list, so a wrong prediction is evicted first
    // the experts prot_ids of layer il_prot keep their slots (the graph of that layer reads them)
    void prefetch(int32_t il, const std::vector<int32_t> & pred, int32_t il_prot, const int32_t * prot_ids, size_t n_prot,
            size_t max_fill, std::vector<fill> & fills) {
        fills.clear();
        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        if (++prot_gen == 0) {
            std::fill(prot.begin(), prot.end(), 0);
            prot_gen = 1;
        }
        prot_il = il_prot;
        for (size_t i = 0; i < n_prot; ++i) {
            prot[prot_ids[i]] = prot_gen;
        }
        for (int32_t e : pred) {
            seen[e] = seen_gen;
        }
        int32_t * slots = slot_map[il];
        for (int32_t e : pred) {
            if (slots[e] < n_slots || fills.size() >= max_fill) {
                continue;
            }
            const int32_t sl = victim(il);
            if (key_of[sl] >= 0) {
                slot_map[key_layer(key_of[sl])][key_expert(key_of[sl])] = empty;
            } else {
                n_filled++;
            }
            key_of[sl] = make_key(il, e);
            slots[e]   = sl;
            move(sl, 0);
            fills.push_back({ e, sl });
        }
        prot_il = -1;
    }

    // give a slot to each expert selected by ids (n_tokens tokens) in layer il
    // n_cpu(n) of the n misses are left to the CPU and read a zero slot on the device, they are not cached
    // a zero slot is used at most once per token, a miss that does not get one is cached instead
    // returns false if the ids select more distinct experts than there are slots
    template <typename F>
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, F && n_cpu,
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit, bool tick = true) {
        fills.clear();
        cpu.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_slots) {
            return false;
        }

        int32_t * slots = slot_map[il];

        // update the CRF of all selected experts and promote hits before choosing victims for misses
        misses.clear();
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            use(il, key);
            if (slots[e] < n_slots) {
                move(slots[e], class_of(key));
                n_hit++;
            } else {
                misses.push_back(e);
            }
        }

        // the misses with the lowest CRF are left to the CPU, a miss that keeps being used gains CRF and enters the cache
        // all misses are used at the same clock, so their CRF compare without decay
        const size_t n_c = std::min(n_cpu(misses.size()), misses.size());
        if (n_c > 0) {
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                const float crf_a = crf[make_key(il, a)];
                const float crf_b = crf[make_key(il, b)];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
            GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
            token_zero.assign(n_tokens, 0);
            size_t n_keep = n_c;
            for (size_t i = 0; i < n_keep; ) {
                const int32_t e = misses[i];
                uint64_t used = 0;
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            used |= token_zero[it];
                        }
                    }
                }
                int32_t z = 0;
                while (z < 64 && (used >> z & 1)) {
                    z++;
                }
                if (z >= n_zero) {
                    std::swap(misses[i], misses[--n_keep]);
                    continue;
                }
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            token_zero[it] |= 1ull << z;
                        }
                    }
                }
                slots[e] = n_slots + z;
                cpu.push_back({ e, n_slots + z });
                i++;
            }
            misses.erase(misses.begin(), misses.begin() + n_keep);
        }

        // fill the misses in expert order: victim() takes unused slots, and slots filled by one plan(), in list order,
        // so consecutive experts often get consecutive slots and one upload
        std::sort(misses.begin(), misses.end());
        for (int32_t e : misses) {
            const int32_t s = victim(il);
            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
            } else {
                n_filled++;
            }
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            slots[e]  = s;
            move(s, class_of(key));
            fills.push_back({ e, s });
        }
        if (tick) {
            clock[il] += n_tokens;
        }
        return true;
    }
};

// gate, up, down or gate_up, down
static std::vector<ggml_tensor *> llama_moe_cache_layer_experts(const llama_layer & layer) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
        }
    }
    return res;
}

static bool llama_moe_cache_same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || !ggml_are_same_shape(a[i], b[i]) || a[i]->nb[2] != b[i]->nb[2]) {
            return false;
        }
    }
    return true;
}

static bool llama_moe_cache_is_host_weight(const ggml_tensor * t) {
    return t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

}

// parallel memcpy for the upload staging: the calling thread and n-1 workers each copy a part
// the workers spin for ~2 ms after their last job (decode calls it every few hundred us), then sleep
struct moe_copy_pool {
    std::vector<std::thread> th;
    std::atomic<uint64_t> gen{0};
    std::atomic<int> done{0};
    std::atomic<bool> stop{false};
    std::mutex m;
    std::condition_variable cv;
    uint8_t * dst = nullptr;
    const uint8_t * src = nullptr;
    size_t n = 0;
    int nt = 1;

    explicit moe_copy_pool(int n_threads) : nt(std::max(n_threads, 1)) {
        for (int i = 1; i < nt; ++i) {
            th.emplace_back([this, i] { worker(i); });
        }
    }
    ~moe_copy_pool() {
        {
            std::lock_guard<std::mutex> lk(m);
            stop = true;
            gen.fetch_add(1);
        }
        cv.notify_all();
        for (auto & t : th) {
            t.join();
        }
    }
    void part(int i) {
        const size_t per = ((n + nt - 1)/nt + 63) & ~(size_t) 63;
        const size_t b = std::min(n, per*i);
        const size_t e = std::min(n, b + per);
        if (e > b) {
            memcpy(dst + b, src + b, e - b);
        }
    }
    void worker(int i) {
        uint64_t seen = 0;
        while (true) {
            const auto t0 = std::chrono::steady_clock::now();
            int spins = 0;
            while (gen.load(std::memory_order_acquire) == seen) {
                if ((++spins & 1023) == 0 && std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(2)) {
                    std::unique_lock<std::mutex> lk(m);
                    cv.wait(lk, [&] { return gen.load(std::memory_order_acquire) != seen; });
                    break;
                }
                std::this_thread::yield();
            }
            seen = gen.load(std::memory_order_acquire);
            if (stop) {
                return;
            }
            part(i);
            done.fetch_add(1, std::memory_order_release);
        }
    }
    void copy(uint8_t * d, const uint8_t * s, size_t size) {
        if (nt == 1 || size < (256u << 10)) {
            memcpy(d, s, size);
            return;
        }
        dst = d; src = s; n = size;
        done.store(0, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(m);
            gen.fetch_add(1, std::memory_order_release);
        }
        cv.notify_all();
        part(0);
        while (done.load(std::memory_order_acquire) < nt - 1) {
            std::this_thread::yield();
        }
    }
};

struct llama_moe_cache::impl {
    // a GPU with its own budget and banks, it caches the layers assigned to it
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        size_t host_bytes = 0; // host experts of the layers it caches
        double split = 0.0;    // share of the budget

        // banks and their views
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;

        // pinned staging ring for uploads from pageable (mmap) host experts: the CPU copies a chunk into a free slot
        // while the GPU reads the previous one, instead of the driver's synchronous pageable copy
        struct stager {
            bool tried = false;
            ggml_backend_buffer_ptr buf;
            uint8_t * base = nullptr;
            size_t chunk = 0;
            int next = 0;
            std::vector<ggml_backend_event_t> ev;
            std::vector<char> pending;
            ~stager() {
                for (auto e : ev) {
                    ggml_backend_event_free(e);
                }
            }
        };
        std::unique_ptr<stager> stage = std::make_unique<stager>();
        std::unique_ptr<moe_copy_pool> pool;

        // prefetch uploads run on a second stream of the device, the compute stream waits for pf_done before reading them
        bool pf_tried = false;
        ggml_backend_t pf_backend = nullptr;
        ggml_backend_event_t pf_done = nullptr;
        bool pf_pending = false;

        // the prefetch uploads (memcpy into the staging ring + async copies) run on a worker thread, so the compute
        // stream gets the next layer's kernels without waiting for them
        struct pf_state {
            std::thread thread;
            std::mutex m;
            std::condition_variable cv;
            std::atomic<bool> busy{false};
            bool stop = false;
            std::function<void()> job;
        };
        std::unique_ptr<pf_state> pw = std::make_unique<pf_state>();
    };

    // layers of the same device with the same expert tensor layout share the banks and the LRU of a group
    struct group {
        int32_t id;                       // device
        std::vector<ggml_tensor *> ref;   // expert tensors of the first layer
        std::vector<int32_t> layers;
        std::vector<ggml_tensor *> banks; // device storage of all slots, one per expert tensor
        size_t host_bytes = 0;
        int32_t n_canon = 0; // layers with weights of their own
        int32_t n_slots = 0;
        moe_cache_lru lru;
    };

    struct layer {
        int32_t ig = -1;                    // -1 if the layer is not cached
        ggml_tensor * slot_map = nullptr;   // I32 [1, n_expert] in host memory
        ggml_tensor * slot_map_cpu = nullptr; // looked up in place of slot_map by the graphs with a CPU part, if cpu_share > 0, its data is not used
        ggml_tensor * cpu_map  = nullptr;   // I32 [1, n_expert] in host memory, if cpu_share > 0
        std::vector<int32_t> cpu_experts;   // experts set in cpu_map
        uint32_t cpu_acc = 0;               // fraction of a miss carried over to the next plan, in 1/65536
        int32_t n_used = 0;                 // experts selected per token by the graph, set by build_lookup
        ggml_tensor * pred = nullptr;       // I32 [K, n_tokens] experts of the next layer predicted from this layer's router input
        std::vector<int32_t> pred_set;      // distinct experts predicted for this layer by the previous one
        bool pred_valid = false;
        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks
    };

    struct binding {
        int32_t il;
        int32_t ip;           // index of the bank
        ggml_tensor * cached; // view of the bank used in place of the host experts
    };

    struct stats {
        size_t hits   = 0;
        size_t misses = 0;
        size_t cpu    = 0; // misses computed on the CPU
        size_t bytes  = 0;
    };

    static constexpr int64_t max_batch = 32;

    struct {
        int64_t plan = 0, up = 0, wait = 0, host = 0, between = 0, n_between = 0, last_out = 0, n = 0;
    } prof;

    // prefetch prediction quality: misses / selected experts of a layer that the previous layer predicted
    struct {
        size_t miss = 0, miss_pred = 0, sel = 0, sel_pred = 0, pred = 0, n = 0;
        size_t fills = 0, bytes = 0, calls = 0;
    } pf;
    std::vector<moe_cache_lru::fill> pf_fills;
    std::vector<int32_t> pred_buf;

    int32_t n_expert_used;

    stats stats_small; // up to 8 tokens per ubatch
    stats stats_large;
    stats stats_copy;  // experts copied from the cache for large batches
    size_t stats_upload_large = 0; // bytes of host experts uploaded through the staging ring for large batches

    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    // looped models run the same weights several times per token: the later visits of a layer share the slot map,
    // the slots and the use statistics of its first visit (canon[il]), so each expert is cached once
    std::vector<int32_t> canon;
    std::unordered_map<const ggml_tensor *, binding> bindings; // host experts -> cached experts
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, bool>> layer_of; // slot map -> layer, and if the graph that looks it up has a CPU part

    std::vector<int32_t> ids;
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;

    float    cpu_share = 0.0f;
    uint32_t cpu_share_q = 0; // cpu_share in 1/65536, integer so that a simulator can reproduce the rounding
    int32_t  n_zero    = 0; // zero slots per group

    // LLAMA_MOE_CACHE_TRACE: the selected experts of each slot lookup, for a simulator of the cache
    FILE * trace = nullptr;

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    // LLAMA_MOE_CACHE_PREFAULT (default 1): after load, background threads touch every page of the host experts, so the
    // first long prompt does not pay ~5M soft page faults (~10-15 s for 20 GB) while the GPU waits for its uploads
    std::vector<std::thread> prefault_threads;
    std::atomic<bool> prefault_stop{false};
    std::atomic<int64_t> prefault_done_us{0};

    void start_prefault() {
        const char * env = getenv("LLAMA_MOE_CACHE_PREFAULT");
        const int n_threads = env != nullptr ? atoi(env) : 1;
        if (n_threads <= 0) {
            return;
        }
        std::vector<std::pair<const uint8_t *, size_t>> ranges;
        size_t total = 0;
        for (const auto & l : layers) {
            if (l.ig < 0) {
                continue;
            }
            for (const ggml_tensor * w : l.experts) {
                ranges.push_back({ (const uint8_t *) w->data, ggml_nbytes(w) });
                total += ggml_nbytes(w);
            }
        }
        if (ranges.empty()) {
            return;
        }
        const int nt = std::min(n_threads == 1 ? 4 : n_threads, 8);
        LLAMA_LOG_INFO("llama_moe_cache: prefaulting %.2f GiB of host experts on %d background threads\n", total/1073741824.0, nt);
        auto t0 = std::make_shared<int64_t>(ggml_time_us());
        auto left = std::make_shared<std::atomic<int>>(nt);
        for (int t = 0; t < nt; ++t) {
            prefault_threads.emplace_back([this, ranges, t, nt, t0, left, total] {
#ifdef _WIN32
                SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#endif
                const size_t page = 4096;
                volatile uint8_t sink = 0;
                // interleave 1 MiB blocks between the threads
                size_t blk = 0;
                for (const auto & r : ranges) {
                    for (size_t off = 0; off < r.second; off += (1u << 20), ++blk) {
                        if ((int) (blk % nt) != t) {
                            continue;
                        }
                        if (prefault_stop.load(std::memory_order_relaxed)) {
                            return;
                        }
                        const size_t end = std::min(r.second, off + (1u << 20));
                        for (size_t o = off; o < end; o += page) {
                            sink = sink + r.first[o];
                        }
                    }
                }
                if (left->fetch_sub(1) == 1) {
                    const int64_t us = ggml_time_us() - *t0;
                    prefault_done_us = us;
                    LLAMA_LOG_INFO("llama_moe_cache: prefault done, %.2f GiB in %.1f s\n", total/1073741824.0, us/1e6);
                }
            });
        }
    }

    impl(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
            n_expert_used(model.hparams.n_expert_used_max()), layers(model.layers.size()), cpu_share(std::clamp(cpu_share, 0.0f, 1.0f)) {
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                auto & d = devices.emplace_back();
                d.backend = backends[i];
                d.buft    = bufts[i];
            }
        }
        if (devices.empty()) {
            throw std::runtime_error("MoE cache requires a GPU backend");
        }
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("MoE cache does not support tensor parallelism");
        }
        if (model.hparams.n_expert == 0 || n_expert_used == 0) {
            throw std::runtime_error("MoE cache requires a MoE model");
        }

        // only cache layers that keep all of their experts in host memory, on the device the layer is assigned to
        canon.resize(model.layers.size());
        for (size_t il = 0; il < model.layers.size(); ++il) {
            canon[il] = (int32_t) model.hparams.loop_visit(model.hparams.loop_layer((uint32_t) il));
            if (canon[il] < 0 || canon[il] > (int32_t) il || getenv("LLAMA_MOE_CACHE_NO_ALIAS") != nullptr) {
                canon[il] = (int32_t) il;
            }
        }
        for (size_t il = 0; il < model.layers.size(); ++il) {
            auto experts = llama_moe_cache_layer_experts(model.layers[il]);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_host_weight)) {
                continue;
            }
            const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return ggml_backend_get_device(d.backend) == model.dev_layer(il); });
            if (it_dev == devices.end()) {
                continue;
            }
            const int32_t id = (int32_t) (it_dev - devices.begin());
            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) { return g.id == id && llama_moe_cache_same_layout(g.ref, experts); });
            if (it == groups.end()) {
                groups.emplace_back();
                it = groups.end() - 1;
                it->id  = id;
                it->ref = experts;
            }
            it->layers.push_back(il);
            if (canon[il] != (int32_t) il) {
                continue; // the weights of its first visit
            }
            it->n_canon++;
            for (const ggml_tensor * t : experts) {
                it->host_bytes         += ggml_nbytes(t);
                devices[id].host_bytes += ggml_nbytes(t);
            }
        }
        if (groups.empty()) {
            LLAMA_LOG_WARN("%s: no layer has all of its experts in host memory, MoE cache is disabled\n", __func__);
            return;
        }

        // with misses on the CPU, the n_zero slots after the cached ones stay zero: the device computes these misses as zero
        // one extra slot at the end, CUDA MMQ can read past the last expert
        n_zero = cpu_share > 0.0f ? std::min<int32_t>(n_expert_used, 64) : 0;
        auto alloc_size = [&](const group & g, int32_t n_slots) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            size_t res = 0;
            for (const ggml_tensor * t : g.ref) {
                res += GGML_PAD(t->nb[2]*(n_slots + n_zero + 1), alignment);
            }
            return res;
        };

        // the budget is split among the devices with host experts like the layers, by the tensor split or by default by free memory
        const float * tensor_split = model.tensor_split();
        const bool split_by_free = tensor_split == nullptr ||
            std::all_of(tensor_split, tensor_split + model.n_devices(), [](float x) { return x == 0.0f; });
        double split_sum = 0.0;
        for (device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            if (split_by_free) {
                size_t free;
                size_t total;
                ggml_backend_dev_memory(dev, &free, &total);
                d.split = (double) free;
            } else {
                const auto it = std::find_if(model.devices.begin(), model.devices.end(), [&](const llama_device & ld) { return ld.dev == dev; });
                GGML_ASSERT(it != model.devices.end());
                d.split = (double) tensor_split[it - model.devices.begin()];
            }
            split_sum += d.split;
        }
        if (split_sum == 0.0) {
            // the devices do not report their free memory
            for (device & d : devices) {
                d.split    = d.host_bytes > 0 ? 1.0 : 0.0;
                split_sum += d.split;
            }
        }

        // within a device the budget is split by the size of the experts, so each group caches the same fraction of its experts
        cpu_share_q = (uint32_t) std::lround(cpu_share*65536.0f);
        if (const char * path = getenv("LLAMA_MOE_CACHE_TRACE"); path != nullptr && *path != '\0') {
            trace = fopen(path, "wb");
            if (trace == nullptr) {
                throw std::runtime_error(std::string("failed to open the MoE cache trace ") + path);
            }
            write_trace_header(split_sum);
        }
        std::vector<size_t> n_tensors(devices.size(), 0);
        size_t n_tensors_host = 0;
        for (group & g : groups) {
            const device & d = devices[g.id];
            const int32_t n_expert  = g.ref[0]->ne[2];
            const size_t  budget    = (size_t) ((double) size*d.split/split_sum*g.host_bytes/d.host_bytes);
            const int32_t max_slots = g.n_canon*n_expert;
            while (g.n_slots < max_slots && alloc_size(g, g.n_slots + 1) <= budget) {
                g.n_slots++;
            }
            if (g.n_slots < n_expert_used) {
                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
                g.n_slots = 0;
                continue;
            }
            g.lru.init(model.layers.size(), n_expert, g.n_slots);
            n_tensors[g.id] += g.ref.size()*(1 + g.layers.size());
            n_tensors_host  += g.layers.size()*(n_zero > 0 ? 3 : 1); // slot maps and CPU map
        }
        if (n_tensors_host == 0) {
            throw std::runtime_error("MoE cache is too small to hold the experts of one token");
        }

        auto init_ctx = [](size_t n_tensors) {
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context_ptr res(ggml_init(params));
            if (!res) {
                throw std::runtime_error("failed to create the MoE cache context");
            }
            return res;
        };
        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_tensors[id] > 0) {
                devices[id].ctx = init_ctx(n_tensors[id]);
            }
        }
        ctx_host  = init_ctx(n_tensors_host);
        ctx_views = init_ctx(2);

        ggml_backend_buffer_type_t buft_host = ggml_backend_cpu_buffer_type();
        const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            ggml_context * ctx = devices[g.id].ctx.get();
            for (const ggml_tensor * t : g.ref) {
                ggml_tensor * bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], g.n_slots + n_zero + 1);
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                g.banks.push_back(bank);
            }
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                l.ig      = (int32_t) ig;
                l.experts = llama_moe_cache_layer_experts(model.layers[il]);
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * bank   = g.banks[ip];
                    ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], g.n_slots + n_zero, bank->nb[1], bank->nb[2], 0);
                    ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                    bindings[l.experts[ip]] = { il, (int32_t) ip, cached };
                }
                l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                layer_of[l.slot_map] = { il, false };
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
                if (n_zero > 0) {
                    l.slot_map_cpu = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.slot_map_cpu, "moe_cache.slot_map_cpu-%d", il);
                    layer_of[l.slot_map_cpu] = { il, true };
                    buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map_cpu), alignment_host);
                    l.cpu_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.cpu_map, "moe_cache.cpu_map-%d", il);
                    buf_host_size += GGML_PAD(ggml_nbytes(l.cpu_map), alignment_host);
                }
            }
            devices[g.id].buf_size += alloc_size(g, g.n_slots);
        }

        // with no_alloc, dummy buffers are attached so the memory use can still be measured, see llama_context::memory_breakdown
        for (device & d : devices) {
            if (!d.ctx) {
                continue;
            }
            d.buf = llama_memory_bufs::alloc_buf(d.ctx.get(), d.buft, no_alloc, "MoE cache");
            if (!no_alloc) {
                ggml_backend_buffer_clear(d.buf.get(), 0);
                d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
            }
        }
        buf_host = llama_memory_bufs::alloc_buf(ctx_host.get(), buft_host, no_alloc, "MoE cache slot maps");
        if (!no_alloc) {
            ggml_backend_buffer_clear(buf_host.get(), 0xff); // the CPU maps are -1
            buf_host_size = ggml_backend_buffer_get_size(buf_host.get());

            for (group & g : groups) {
                for (int32_t il : g.layers) {
                    if (layers[il].slot_map != nullptr && canon[il] == il) {
                        int32_t * slots = (int32_t *) layers[il].slot_map->data;
                        std::fill(slots, slots + layers[il].slot_map->ne[1], g.lru.empty);
                        g.lru.slot_map[il] = slots;
                    }
                }
                for (int32_t il : g.layers) {
                    if (layers[il].slot_map != nullptr && canon[il] != il) {
                        GGML_ASSERT(layers[canon[il]].ig == layers[il].ig && layers[canon[il]].slot_map != nullptr);
                        layers[il].slot_map->data = layers[canon[il]].slot_map->data; // one slot map for all visits
                    }
                }
            }
        }

        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB for %.2f MiB of host experts, %.0f%% of the misses on the CPU\n", __func__,
                ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0, 100.0*cpu_share);
            for (const group & g : groups) {
                if (g.id == (int32_t) id) {
                    LLAMA_LOG_INFO("%s: %2zu layers, %s: %5d slots (%.1f%%, %.1f tokens worth)\n", __func__,
                        (size_t) g.n_canon, ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/(g.n_canon*g.ref[0]->ne[2]),
                        (double) g.n_slots/(g.layers.size()*n_expert_used));
                }
            }
        }
    }

    // the device that caches layer il
    ggml_backend_t backend(int32_t il) const {
        return devices[groups[layers[il].ig].id].backend;
    }

    // trace format, little endian: "MCT1", then u32 n_layer, n_expert_used, n_group
    // per group: u32 device, n_expert, n_layers, the layers (u32), f64 split, split_sum, u64 group host bytes, device host bytes, alignment,
    //            u32 n_tensors, the bytes of one expert of each tensor (u64)
    // then one record per slot lookup: i32 layer, experts per token, n_ids, the ids (i32)
    void write_trace_header(double split_sum) {
        auto u32 = [&](uint32_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto u64 = [&](uint64_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto f64 = [&](double   v) { fwrite(&v, sizeof(v), 1, trace); };
        fwrite("MCT1", 1, 4, trace);
        u32(layers.size());
        u32(n_expert_used);
        u32(groups.size());
        for (const group & g : groups) {
            const device & d = devices[g.id];
            u32(g.id);
            u32(g.ref[0]->ne[2]);
            u32(g.layers.size());
            for (int32_t il : g.layers) {
                u32(il);
            }
            f64(d.split);
            f64(split_sum);
            u64(g.host_bytes);
            u64(d.host_bytes);
            u64(ggml_backend_buft_get_alignment(d.buft));
            u32(g.ref.size());
            for (const ggml_tensor * t : g.ref) {
                u64(t->nb[2]);
            }
        }
    }

    void write_trace(int32_t il, int32_t n_used) {
        const int32_t rec[3] = { il, n_used, (int32_t) ids.size() };
        fwrite(rec, sizeof(int32_t), 3, trace);
        fwrite(ids.data(), sizeof(int32_t), ids.size(), trace);
    }

    ~impl() {
        prefault_stop = true;
        for (auto & t : prefault_threads) {
            t.join();
        }
        log_stats();
        for (auto & d : devices) {
            if (d.pw->thread.joinable()) {
                pf_wait_host(d);
                {
                    std::lock_guard<std::mutex> lk(d.pw->m);
                    d.pw->stop = true;
                }
                d.pw->cv.notify_one();
                d.pw->thread.join();
            }
            if (d.pf_backend) {
                ggml_backend_synchronize(d.pf_backend);
                ggml_backend_event_free(d.pf_done);
                ggml_backend_free(d.pf_backend);
            }
        }
        if (trace != nullptr) {
            fclose(trace);
        }
    }

    // the slot map of layer il, if its experts can be read from the cache for n_tokens tokens, nullptr otherwise
    // cpu_part: the graph computes the misses in the CPU map of the layer (see get_cpu_map)
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        const layer & l = layers[il];

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
        if (n_tokens == 0 || n_tokens > max_batch || std::min(n_tokens*n_expert_used, l.slot_map->ne[1]) > groups[l.ig].n_slots) {
            return nullptr;
        }
        GGML_ASSERT(!cpu_part || l.slot_map_cpu != nullptr);
        return cpu_part ? l.slot_map_cpu : l.slot_map;
    }

    // the experts of layer il computed on the CPU: I32 [1, n_expert] in host memory, e for these experts, -1 for the others
    // nullptr if no misses of layer il are computed on the CPU for ubatches of n_tokens tokens
    ggml_tensor * get_cpu_map(int32_t il, int64_t n_tokens) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].cpu_map == nullptr) {
            return nullptr;
        }
        // the scheduler would run the CPU part on a device that offloads such batches from host weights
        ggml_tensor probe = {};
        probe.op    = GGML_OP_MUL_MAT_ID;
        probe.type  = GGML_TYPE_F32;
        probe.ne[0] = 1;
        probe.ne[1] = n_expert_used;
        probe.ne[2] = n_tokens;
        probe.ne[3] = 1;
        for (const device & d : devices) {
            if (ggml_backend_offload_op(d.backend, &probe)) {
                return nullptr;
            }
        }
        return layers[il].cpu_map;
    }

    ggml_tensor * get_experts(const ggml_tensor * w) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.cached : nullptr;
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return 0;
        }
        const binding & b = it->second;
        const group & g = groups[layers[b.il].ig];
        if (backend != devices[g.id].backend) {
            return 0;
        }
        pf_join(devices[g.id]);

        // large batches only read the cache, so the experts used in generation stay in it
        const int32_t * slots = g.lru.slot_map[canon[b.il]];
        if (slots == nullptr || slots[e] >= g.n_slots) {
            return 0;
        }
        int64_t n = 1;
        while (e + n <= last && slots[e + n] < g.n_slots && slots[e + n] == slots[e] + n) {
            n++;
        }

        ggml_tensor * bank = g.banks[b.ip];
        ggml_reset(ctx_views.get());
        ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], slots[e]*bank->nb[2]);
        ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  e*dst->nb[2]);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);

        stats_copy.hits  += n;
        stats_copy.bytes += ggml_nbytes(src_view);

        return n;
    }

    // true if the staging ring of d is usable for uploads from w (LLAMA_MOE_CACHE_STAGE=0 turns it off)
    bool stage_ready(device & d, const ggml_tensor * w) {
        static const int stage_on = [] {
            const char * env = getenv("LLAMA_MOE_CACHE_STAGE");
            return env != nullptr ? atoi(env) : 1;
        }();
        if (!stage_on) {
            return false;
        }
        ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
        ggml_backend_buffer_type_t host = ggml_backend_dev_host_buffer_type(dev);
        if (host == nullptr || (w->buffer != nullptr && ggml_backend_buffer_get_type(w->buffer) == host)) {
            return false; // no pinned memory, or the experts are pinned already
        }
        auto & s = *d.stage;
        if (!s.tried) {
            s.tried = true;
            const char * env_mib = getenv("LLAMA_MOE_CACHE_STAGE_MIB");
            const char * env_n   = getenv("LLAMA_MOE_CACHE_STAGE_SLOTS");
            const size_t mib = env_mib ? (size_t) atoll(env_mib) : 4;
            const int    n   = env_n   ? atoi(env_n) : 4;
            s.chunk = std::max<size_t>(mib, 1) << 20;
            s.buf.reset(ggml_backend_buft_alloc_buffer(host, s.chunk*n));
            bool ok = s.buf != nullptr;
            for (int i = 0; ok && i < n; ++i) {
                ggml_backend_event_t e = ggml_backend_event_new(dev);
                ok = e != nullptr;
                if (ok) {
                    s.ev.push_back(e);
                    s.pending.push_back(0);
                }
            }
            if (ok) {
                const char * env_t = getenv("LLAMA_MOE_CACHE_STAGE_THREADS");
                d.pool = std::make_unique<moe_copy_pool>(env_t ? atoi(env_t) : 3);
                s.base = (uint8_t *) ggml_backend_buffer_get_base(s.buf.get());
                LLAMA_LOG_INFO("llama_moe_cache: pinned upload staging %d x %zu MiB on %s\n", n, s.chunk >> 20, ggml_backend_dev_name(dev));
            } else {
                LLAMA_LOG_WARN("llama_moe_cache: no pinned upload staging, pageable uploads\n");
                s.buf.reset();
            }
        }
        return s.base != nullptr;
    }

    void upload(device & d, bool staged, ggml_tensor * t, const uint8_t * src, size_t off, size_t size, ggml_backend_t be = nullptr) {
        if (be == nullptr) {
            be = d.backend;
        }
        if (!staged) {
            ggml_backend_tensor_set_async(be, t, src, off, size);
            return;
        }
        auto & s = *d.stage;
        const int n_slots = (int) s.ev.size();
        while (size > 0) {
            const size_t n = std::min(size, s.chunk);
            const int i = s.next;
            s.next = (s.next + 1) % n_slots;
            if (s.pending[i]) {
                ggml_backend_event_synchronize(s.ev[i]);
            }
            uint8_t * p = s.base + (size_t) i*s.chunk;
            d.pool->copy(p, src, n);
            ggml_backend_tensor_set_async(be, t, p, off, n);
            ggml_backend_event_record(s.ev[i], be);
            s.pending[i] = 1;
            src  += n;
            off  += n;
            size -= n;
        }
    }

    // wait until the worker has issued the prefetch uploads
    static void pf_wait_host(device & d) {
        while (d.pw->busy.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
    }

    static void pf_worker(device * d) {
        while (true) {
            std::function<void()> job;
            {
                std::unique_lock<std::mutex> lk(d->pw->m);
                d->pw->cv.wait(lk, [&] { return d->pw->stop || d->pw->job; });
                if (d->pw->stop) {
                    return;
                }
                job = std::move(d->pw->job);
                d->pw->job = nullptr;
            }
            job();
            d->pw->busy.store(false, std::memory_order_release);
        }
    }

    bool upload_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, size_t offset, size_t size) {
        static const bool on = [] {
            const char * env = getenv("LLAMA_MOE_CACHE_STAGE_LARGE");
            return env != nullptr && atoi(env) != 0; // off by default: with warm pages the driver's pageable copy is faster
        }();
        if (!on) {
            return false;
        }
        for (auto & d : devices) {
            if (d.backend == backend) {
                if (!stage_ready(d, w)) {
                    return false;
                }
                pf_join(d);
                upload(d, true, dst, (const uint8_t *) w->data + offset, offset, size);
                stats_upload_large += size;
                return true;
            }
        }
        return false;
    }

    // the compute stream waits for the prefetch uploads in flight
    void pf_join(device & d) {
        pf_wait_host(d);
        if (d.pf_pending) {
            ggml_backend_event_wait(d.backend, d.pf_done);
            d.pf_pending = false;
        }
    }

    bool pf_ready(device & d) {
        if (!d.pf_tried) {
            d.pf_tried = true;
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            d.pf_backend = ggml_backend_dev_init(dev, nullptr);
            d.pf_done    = d.pf_backend ? ggml_backend_event_new(dev) : nullptr;
            if (d.pf_backend == nullptr || d.pf_done == nullptr) {
                LLAMA_LOG_WARN("llama_moe_cache: no second stream for prefetch\n");
                if (d.pf_backend) {
                    ggml_backend_free(d.pf_backend);
                    d.pf_backend = nullptr;
                }
            } else {
                LLAMA_LOG_INFO("llama_moe_cache: expert prefetch on a second stream of %s\n", ggml_backend_dev_name(dev));
                d.pw->thread = std::thread(pf_worker, &d);
            }
        }
        return d.pf_backend != nullptr;
    }

    // upload fills of layer il into the banks of group g on backend be
    size_t upload_fills(device & dv, group & g, layer & l, const std::vector<moe_cache_lru::fill> & fl, ggml_backend_t be) {
        size_t bytes = 0;
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w    = l.experts[ip];
            ggml_tensor       * bank = g.banks[ip];
            const size_t expert_size = w->nb[2];
            const bool staged = !fl.empty() && stage_ready(dv, w);
            for (size_t i = 0; i < fl.size();) {
                size_t n = 1;
                while (i + n < fl.size() && fl[i + n].expert == fl[i].expert + (int32_t) n && fl[i + n].slot == fl[i].slot + (int32_t) n) {
                    n++;
                }
                upload(dv, staged, bank, (const uint8_t *) w->data + fl[i].expert*expert_size, fl[i].slot*expert_size, n*expert_size, be);
                bytes += n*expert_size;
                i += n;
            }
        }
        return bytes;
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
        const auto it = layer_of.find(src);
        if (it == layer_of.end()) {
            return false;
        }
        const int32_t il      = it->second.first;
        const bool    has_cpu = it->second.second;
        layer & l = layers[il];
        group & g = groups[l.ig];

        GGML_ASSERT(backend == devices[g.id].backend);
        const int64_t t_in = ggml_time_us();

        // the get_rows that looks up the slots of the selected experts
        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
            }
        }
        GGML_ASSERT(lookup != nullptr);

        // the selected experts must be computed in an earlier split
        // the scheduler starts a new split at the lookup because it reads a host weight, unless the lookup is the first node of its split
        const ggml_tensor * sel = lookup->src[1];
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == sel || node == sel->view_src) {
                GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
            }
        }
        GGML_ASSERT(ggml_is_contiguous(sel));
        GGML_ASSERT(sel->op == GGML_OP_RESHAPE); // of the [n_expert_used, n_tokens] ids, see build_lookup

        const int32_t n_used = (int32_t) sel->src[0]->ne[0];
        const int64_t n_tokens = ggml_nelements(sel)/n_used;

        ids.resize(ggml_nelements(sel));
        ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));
        const bool has_pred = l.pred != nullptr && ggml_nelements(sel) <= 8*(int64_t) std::max(l.n_used, 1) && il + 1 < (int32_t) layers.size();
        if (has_pred) {
            pred_buf.resize(ggml_nelements(l.pred));
            ggml_backend_tensor_get_async(backend, l.pred, pred_buf.data(), 0, ggml_nbytes(l.pred));
        }
        ggml_backend_synchronize(backend);
        const int64_t t_sync = ggml_time_us();

        if (trace != nullptr) {
            write_trace(il, n_used);
        }

        // part of the misses is computed on the CPU once the cache is full, the carry keeps the share right on average
        // only small batches (decode, a few parallel chats): a big prompt batch reuses each uploaded expert for many tokens,
        // so uploading beats computing on the CPU there (LLAMA_MOE_CACHE_CPU_MAX_TOKENS, default 64)
        static const int64_t cpu_max_tokens = [] {
            const char * env = getenv("LLAMA_MOE_CACHE_CPU_MAX_TOKENS");
            return env != nullptr ? (int64_t) atoll(env) : (int64_t) 64;
        }();
        const uint32_t share_q = has_cpu && g.lru.n_filled == g.lru.n_slots && n_tokens <= cpu_max_tokens ? cpu_share_q : 0;
        auto n_cpu = [&](size_t n_miss) {
            const uint64_t acc = (uint64_t) n_miss*share_q + l.cpu_acc;
            l.cpu_acc = acc & 0xffff;
            return (size_t) (acc >> 16);
        };
        size_t n_hit = 0;
        // the layer clock counts tokens: only the first visit of a looped layer advances it
        if (!g.lru.plan(canon[il], ids.data(), ids.size(), sel->src[0]->ne[1], n_used, n_zero, n_cpu, fills, cpu, n_hit, canon[il] == il)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }
        const int64_t t_plan = ggml_time_us();
        if (l.pred_valid) {
            l.pred_valid = false;
            auto in_pred = [&](int32_t e) { return std::find(l.pred_set.begin(), l.pred_set.end(), e) != l.pred_set.end(); };
            pf.miss += fills.size() + cpu.size();
            for (const auto & f : fills) { pf.miss_pred += in_pred(f.expert); }
            for (const auto & f : cpu)   { pf.miss_pred += in_pred(f.expert); }
            std::vector<int32_t> uq(ids.begin(), ids.end());
            std::sort(uq.begin(), uq.end());
            uq.erase(std::unique(uq.begin(), uq.end()), uq.end());
            pf.sel += uq.size();
            for (int32_t e : uq) { pf.sel_pred += in_pred(e); }
            pf.pred += l.pred_set.size();
            pf.n++;
        }
        if (has_pred) {
            layer & l2 = layers[il + 1];
            l2.pred_set.assign(pred_buf.begin(), pred_buf.end());
            std::sort(l2.pred_set.begin(), l2.pred_set.end());
            l2.pred_set.erase(std::unique(l2.pred_set.begin(), l2.pred_set.end()), l2.pred_set.end());
            l2.pred_valid = true;
        }
        if (has_cpu) {
            int32_t * cpu_map = (int32_t *) l.cpu_map->data;
            for (int32_t e : l.cpu_experts) {
                cpu_map[e] = -1;
            }
            l.cpu_experts.clear();
            for (const auto & f : cpu) {
                cpu_map[f.expert] = f.expert;
                l.cpu_experts.push_back(f.expert);
            }
        }

        // upload the missing experts, consecutive experts going to consecutive slots are uploaded together
        size_t bytes = 0;
        device & dv = devices[g.id];
        pf_join(dv); // a mispredicted prefetched slot may be refilled now
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w    = l.experts[ip];
            ggml_tensor       * bank = g.banks[ip];
            const size_t expert_size = w->nb[2];
            const bool staged = !fills.empty() && stage_ready(dv, w);
            for (size_t i = 0; i < fills.size();) {
                size_t n = 1;
                while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                    n++;
                }
                upload(dv, staged, bank, (const uint8_t *) w->data + fills[i].expert*expert_size, fills[i].slot*expert_size, n*expert_size);
                bytes += n*expert_size;
                i += n;
            }
        }

        const int64_t t_up = ggml_time_us();
        stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;
        st.hits   += n_hit;
        st.misses += fills.size() + cpu.size();
        st.cpu    += cpu.size();
        st.bytes  += bytes;

        // the next copy synchronizes the backend before it changes the slot map again
        ggml_backend_tensor_set_async(backend, dst, l.slot_map->data, 0, ggml_nbytes(l.slot_map));

        // prefetch the predicted experts of the next layer on the second stream, while this layer computes
        static const int pf_mode = [] {
            const char * env = getenv("LLAMA_MOE_CACHE_PREFETCH_MODE");
            return env != nullptr ? atoi(env) : 1;
        }();
        static const size_t pf_max = [] {
            const char * env = getenv("LLAMA_MOE_CACHE_PREFETCH_MAX");
            return env != nullptr ? (size_t) atoll(env) : (size_t) 16;
        }();
        if (has_pred && pf_mode != 0) {
            layer & l2 = layers[il + 1];
            group & g2 = groups[l2.ig];
            if (g2.id == g.id && pf_ready(dv)) {
                const bool same = l2.ig == l.ig;
                g2.lru.prefetch(canon[il + 1], l2.pred_set, same ? canon[il] : -1, ids.data(), same ? ids.size() : 0, pf_max, pf_fills);
                if (!pf_fills.empty()) {
                    pf.fills += pf_fills.size();
                    dv.pf_pending = true;
                    static const bool pf_sync = getenv("LLAMA_MOE_CACHE_PREFETCH_SYNC") != nullptr;
                    if (pf_sync) {
                        pf.bytes += upload_fills(dv, g2, l2, pf_fills, dv.pf_backend);
                        ggml_backend_event_record(dv.pf_done, dv.pf_backend);
                    } else {
                        device * dp = &dv; group * gp = &g2; layer * lp = &l2;
                        auto fl = pf_fills;
                        dv.pw->busy.store(true, std::memory_order_release);
                        {
                            std::lock_guard<std::mutex> lk(dv.pw->m);
                            dv.pw->job = [this, dp, gp, lp, fl] {
                                pf.bytes += upload_fills(*dp, *gp, *lp, fl, dp->pf_backend);
                                ggml_backend_event_record(dp->pf_done, dp->pf_backend);
                            };
                        }
                        dv.pw->cv.notify_one();
                    }
                }
                pf.calls++;
            }
        }

        // LLAMA_MOE_CACHE_STATS_EVERY=N: log the statistics every N small-batch lookups (a killed server prints none at exit)
        static const int64_t stats_every = [] {
            const char * env = getenv("LLAMA_MOE_CACHE_STATS_EVERY");
            return env != nullptr ? (int64_t) atoll(env) : (int64_t) 0;
        }();
        if (stats_every > 0 && n_tokens <= 8 && (prof.n + 1) % stats_every == 0) {
            log_stats();
        }
        if (n_tokens <= 8) {
            const int64_t t_out = ggml_time_us();
            prof.wait += t_sync - t_in;
            prof.host += t_out - t_sync;
            prof.plan += t_plan - t_sync;
            prof.up   += t_up - t_plan;
            if (prof.last_out > 0 && t_in - prof.last_out < 5000) {
                prof.between += t_in - prof.last_out;
                prof.n_between++;
            }
            prof.last_out = t_out;
            prof.n++;
        }
        return true;
    }

    void log_stats() const {
        auto log = [](const char * name, const stats & st) {
            const size_t n = st.hits + st.misses;
            if (n == 0) {
                return;
            }
            LLAMA_LOG_INFO("llama_moe_cache: %s: hits = %zu, misses = %zu (%zu on the CPU), hit rate = %.2f%%, uploaded = %.2f MiB\n",
                name, st.hits, st.misses, st.cpu, 100.0*st.hits/n, st.bytes/1024.0/1024.0);
        };
        log("ubatch <= 8", stats_small);
        if (prof.n > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: decode callbacks = %lld, per callback: wait %.1f us, host %.1f us, return->next entry %.1f us\n",
                (long long) prof.n, (double) prof.wait/prof.n, (double) prof.host/prof.n, prof.n_between ? (double) prof.between/prof.n_between : 0.0);
            LLAMA_LOG_INFO("llama_moe_cache: host split: plan %.1f us, cpu map + uploads %.1f us, rest (stats, slot map copy) %.1f us\n",
                (double) prof.plan/prof.n, (double) prof.up/prof.n, (double) (prof.host - prof.plan - prof.up)/prof.n);
        }
        if (pf.n > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: prefetch prediction: %.1f predicted per layer, misses predicted %zu/%zu (%.1f%%), selected predicted %zu/%zu (%.1f%%)\n",
                (double) pf.pred/pf.n, pf.miss_pred, pf.miss, pf.miss ? 100.0*pf.miss_pred/pf.miss : 0.0, pf.sel_pred, pf.sel, pf.sel ? 100.0*pf.sel_pred/pf.sel : 0.0);
        }
        if (pf.calls > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: prefetched %zu experts in %zu layer calls (%.2f per call), %.2f MiB\n",
                pf.fills, pf.calls, (double) pf.fills/pf.calls, pf.bytes/1024.0/1024.0);
        }
        log("ubatch  > 8", stats_large);
        if (stats_upload_large > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %.2f MiB of host experts uploaded through the staging ring\n", stats_upload_large/1024.0/1024.0);
        }
        if (stats_copy.hits > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts copied from the cache, %.2f MiB\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0);
        }
    }
};

llama_moe_cache::llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
    pimpl(new impl(model, no_alloc, backends, bufts, size, cpu_share)) {
    if (!no_alloc) {
        pimpl->start_prefault();
    }
}

llama_moe_cache::~llama_moe_cache() = default;

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w) const {
    return pimpl->get_experts(w);
}

llama_moe_cache_lookup llama_moe_cache::build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const {
    const int32_t il = layer.il;
    ggml_context * ctx0 = g.ctx0;

    // part of the misses may be computed from the host experts, but not with weights before the FFN, LoRAs or rotated experts
    bool cpu_part = !layer.weight_before_ffn && g.loras->empty();
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        cpu_part = cpu_part && !(w != nullptr && g.hdmd != nullptr && g.hdmd->rot.count(w) > 0);
    }

    ggml_tensor * cpu_map  = cpu_part ? pimpl->get_cpu_map(il, selected_experts->ne[1]) : nullptr;
    ggml_tensor * slot_map = pimpl->get_slot_map(il, selected_experts->ne[1], selected_experts->ne[0], cpu_map != nullptr);
    if (slot_map == nullptr) {
        return {};
    }
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        if (w == nullptr) {
            continue;
        }
        ggml_tensor * experts = pimpl->get_experts(w);
        if (experts == nullptr) {
            return {};
        }
        // the device of the cache must compute the matmul, else the scheduler copies the cache to another backend
        ggml_tensor * b = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, experts->ne[0], w == layer.down_exps ? selected_experts->ne[0] : 1, selected_experts->ne[1]);
        if (!ggml_backend_supports_op(pimpl->backend(il), ggml_mul_mat_id(ctx0, experts, b, selected_experts))) {
            return {};
        }
    }

    ggml_tensor * ids = selected_experts;
    if (!ggml_is_contiguous(ids)) {
        ids = ggml_cont(ctx0, ids);
    }
    ids = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));

    // the slot map is a host weight, so the scheduler starts a new split here and copies it with the copy callback
    // the callback reads the selected experts, uploads the missing ones and updates the slot map
    // LLAMA_MOE_CACHE_PREFETCH=K: predict the top K experts of the next layer from this layer's router input
    pimpl->layers[il].pred = nullptr;
    {
        static const int pf_k = [] {
            const char * env = getenv("LLAMA_MOE_CACHE_PREFETCH");
            return env != nullptr ? atoi(env) : 0;
        }();
        const int32_t il2 = il + 1;
        if (pf_k > 0 && layer.router_in != nullptr && selected_experts->ne[1] <= 8 && il2 < (int32_t) pimpl->layers.size() &&
                pimpl->layers[il2].ig >= 0 && il2 < (int32_t) g.model.layers.size() && g.model.layers[il2].ffn_gate_inp != nullptr &&
                g.model.layers[il2].ffn_gate_inp->ne[0] == layer.router_in->ne[0]) {
            ggml_tensor * lg   = g.build_lora_mm(g.model.layers[il2].ffn_gate_inp, layer.router_in);
            ggml_tensor * pred = ggml_cont(ctx0, ggml_argsort_top_k(ctx0, lg, std::min<int64_t>(pf_k, lg->ne[0])));
            ggml_set_output(pred);
            ggml_backend_sched_set_tensor_backend(g.sched, pred, pimpl->backend(il));
            ggml_build_forward_expand(g.gf, pred);
            pimpl->layers[il].pred = pred;
        }
    }

    ggml_tensor * slots = ggml_get_rows(ctx0, slot_map, ids); // [1, n_expert_used*n_tokens]
    if (!ggml_backend_supports_op(pimpl->backend(il), slots)) {
        return {};
    }
    ggml_backend_sched_set_tensor_backend(g.sched, slots, pimpl->backend(il));
    g.cb(slots, "ffn_moe_slots", il);

    // add the lookup now: the transform of a Hadamard-folded expert reads host weights and would start its split first
    ggml_build_forward_expand(g.gf, slots);

    // the misses computed from the host experts, read after the lookup has picked them
    ggml_tensor * cpu_ids = nullptr;
    if (cpu_map != nullptr) {
        cpu_ids = ggml_get_rows(ctx0, cpu_map, ids); // [1, n_expert_used*n_tokens]
        cpu_ids = ggml_reshape_2d(ctx0, cpu_ids, selected_experts->ne[0], selected_experts->ne[1]);
    }

    return { il, ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], selected_experts->ne[1]), cpu_ids };
}

ggml_tensor * llama_moe_cache::build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
        ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const {
    GGML_ASSERT(lookup.slots != nullptr);

    ggml_tensor * experts = build(cur, selected_experts, lookup.slots, true, user_data);
    if (lookup.cpu_ids != nullptr) {
        // the cached experts and the misses computed from the host experts, each reads the others as zero
        // the cached experts come first in the graph, so that they are computed while the misses are
        ggml_build_forward_expand(g.gf, experts);
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.cpu_ids, false, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }

    return experts;
}

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return pimpl->copy(backend, src, dst, graph);
}

int64_t llama_moe_cache::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
    return pimpl->copy_experts(backend, w, dst, e, last);
}

bool llama_moe_cache::upload_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, size_t offset, size_t size) {
    return pimpl->upload_experts(backend, w, dst, offset, size);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    for (const auto & d : pimpl->devices) {
        if (d.buf) {
            res[ggml_backend_buffer_get_type(d.buf.get())] += d.buf_size;
        }
    }
    if (pimpl->buf_host) {
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size;
    }
    return res;
}
