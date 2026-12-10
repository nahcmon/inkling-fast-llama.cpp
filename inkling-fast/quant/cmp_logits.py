"""Compare two llama-perplexity logit files (--kl-divergence-base format): top-1 agreement and mean KLD(base||other).
usage: python cmp_logits.py base.bin other.bin [max_chunks]"""
import sys, struct, numpy as np
def hdr(f):
    assert f.read(8) == b"_logits_"
    n_ctx, n_vocab, n_chunk = struct.unpack("<3i", f.read(12))
    toks = np.frombuffer(f.read(4 * n_chunk * n_ctx), dtype=np.int32)
    return n_ctx, n_vocab, n_chunk, toks
a, b = open(sys.argv[1], "rb"), open(sys.argv[2], "rb")
ha, hb = hdr(a), hdr(b)
assert ha[:2] == hb[:2] and np.array_equal(ha[3][:min(ha[2], hb[2]) * ha[0]], hb[3][:min(ha[2], hb[2]) * ha[0]]), "different tokens"
n_ctx, n_vocab = ha[0], ha[1]
nv = 2 * ((n_vocab + 1) // 2) + 4
per = n_ctx - 1 - n_ctx // 2
n = min(ha[2], hb[2], int(sys.argv[3]) if len(sys.argv) > 3 else 10**9)
same = tot = 0; kld = 0.0
def logp(buf):
    r = np.frombuffer(buf, dtype=np.uint16).reshape(per, nv)
    sc = r[:, :4].copy().view(np.float32)            # scale, min_log_prob
    return r[:, 4:4 + n_vocab].astype(np.float32) * sc[:, :1] + sc[:, 1:2], r[:, 4:4 + n_vocab]
for c in range(n):
    la, ra = logp(a.read(per * nv * 2)); lb, rb = logp(b.read(per * nv * 2))
    same += int((ra.argmax(1) == rb.argmax(1)).sum()); tot += per
    kld += float((np.exp(la.astype(np.float64)) * (la.astype(np.float64) - lb)).sum())
print(f"chunks {n}  tokens {tot}  top-1 {100.0 * same / tot:.3f}%  KLD {kld / tot:.6f}")
