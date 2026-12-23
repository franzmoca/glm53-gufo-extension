# GLM-5.3 Flash backlog

Open work, most promising first. Ranked by the expected gain on sampled
creative text (story, roleplay), then on mixed served use, on streamed
`Bartowski IQ3_XXS`. "ds41 E<n>" refers to the DeepSeek V4.1
Flash extension's experiment log.

## Baseline (2026-12-05)

Served mixed corpus (story, roleplay, code write, code edit, math, explain,
summarize, JSON, translate; 256 tokens; greedy and `temperature 1.0`,
`min_p 0.05`, seeded), fresh server per arm, one run per arm:

| Arm | Greedy (tok/s) | Sampled (tok/s) |
| --- | ---: | ---: |
| AR | 14.28 | 14.29 |
| MTP, 2 drafts, `min_p 0.7` (default) | 21.58 | 20.34 |
| MTP, 1 draft | 19.64 | 18.98 |
| MTP, 3 drafts, `min_p 0.7` | 21.74 | 20.81 |
| MTP, 2 drafts, `min_p 0` | 21.42 | 19.88 |
| MTP, 3 drafts, `min_p 0.5` | 21.64 | 20.62 |
| MTP, 4 drafts, `min_p 0.8` | 22.02 | 21.02 |
| E39/E40 default: sampled p/q drafts, width policy, cap 4 | 22.34-22.38 | 21.51-21.57 |

Replies are identical to AR in every arm, greedy and sampled (sampled
replies since E39 match their own configuration's, not AR's). MTP gains
1.6-1.9x on code, math and JSON but 1.1-1.3x on story and roleplay (draft
acceptance about 42-60%); sampled story and roleplay are fastest with one
draft. `gufo bench` tg128 (48 tok/s MTP) does not reflect served use.

AR decode is 67.8 ms/token against a ~54 ms bandwidth bound (12.9 GB of
weights per token at 241 GB/s); the large kernels run at 89-93% of bandwidth.
The rest: ~4 ms of inter-kernel gaps (~1,300 launches per token, no graphs
with streamed experts), ~2.6 ms of SSD stalls, ~2 ms of small kernels.
Served MTP decode at 97-98% route hits waits 5-8 ms/token on SSD reads.

## Ranked items

One list across areas; the tag names the area.

1. **[streaming] Read path, open points (E50, E51).** Demand reads still wait
    ~4.5 ms a token with both drives mostly idle: misses on the
    critical path. Open: contiguous expert heads in a separate file on the
    model drive (one ~4 MB gate+up read per miss; `fio` gave 7.13 GB/s for
    16 MiB reads at depth 2 against ~6.1 now, but E50's merged tail reads
    gained nothing on the KIOXIA); prefetching the verify rows' experts
    while drafting (E45); a cheaper next-layer prediction (predicting every
    layer hid 1.3 ms of reads but cost 1.1 ms of router passes and 18% more
    bytes); part of E44's gap to Belady.
2. **[kernels] Longer pause after long kernels.** E52's trace: with the next
    kernel already queued on the same stream, the GPU idles 6.6-8.1 us after
    kernels of 60 us or more (~200 a token: dense Q8_0 GEMVs, expert GEMVs)
    and ~2 us after shorter ones, whatever the grid size: ~1 ms of ~67 ms a
    token. Find what the dispatch waits on (end-of-kernel fence, clocks)
    before fusing anything.
3. **[prefill] Real-prompt prefill leads (E54-E56, E62, E64, E65).** A
   13,958-token real prompt now prefills at **515.6 tok/s** (up from 488.2 in
   E61, +5.6%: E62 wider 256-row host prefetch stage + multi-slice incremental
   prefetch +1.46%; E64 MLA zero-spill + `true16` +1.61%; E65 split-precision
   FP16/BF16 WMMA for FP32 `hc_*_fn`/router/indexer GEMMs +3.47%; E67 Wave64
   INT8 WMMA for Q8_0 dense prefill tested at 0.82–1.02× and not kept). Left:
   the second pass re-reading what the first evicted (`L8` 145 misses); the
   served routed pair is 16% slower than in isolation (20.9 vs 18.0 ms); dense
   FP16 runs 27-36 TFLOPS against a 53.5 WMMA peak, level with ds41's.
4. **[spec] Concurrent sessions.** One joint verification and one drafter pass
    for all sessions (ds41 E14, E27, E42: C4/C8 +20-60%). Only with
    `--sessions` above 1.
5. **[spec] Wider verification for prompt-lookup copies.** Not done in E46
    on complexity alone (16-column decode GEMVs, ~1 GiB of KDA snapshots);
    estimated ~53 vs ~43 tok/s on verbatim copies longer than seven tokens
    (code edits, summaries). Needs a measured prototype.
6. **[spec] Recalibrate or self-distill the MTP head for Bartowski IQ3_XXS.**
   Refit its input projection on Bartowski IQ3_XXS hidden states (as a
   third-party DFlash2 drafter refit DFlash2's `fc` by ridge regression), or
   train it on Bartowski IQ3_XXS's own generations. E41: Bartowski IQ3_XXS's
   head predicts Bartowski IQ3_XXS as well as base's predicts base (prose 52-57%
   on both), so only training on prose can help; that drafter reports prose
   acceptance ~0.33 after a refit.
7. **[spec] Block drafter (DFlash2 / DSpine) with the ds41 policy.** DFlash2
   done in E59 (opt-in, Bartowski IQ3_XXS +7.4% greedy) and improved in E61
   (WMMA 2-bit screening head, fused KV, learned acceptance model and full-block
   width policy: +2.9% greedy, +3.9% sampled over E59; +7.1% greedy, +7.9%
   sampled over MTP, beating MTP on 8/9 sampled cases including story and
   roleplay). Still open: a learned acceptance model for temperature-calibrated
   sampled proposals (`GLM53_DFLASH_SAMPLED=1`, `GLM53_DFLASH_TEMP=1.6`), which
   gained +7.9% on sampled story without one.
8. **[streaming] Upstream the expert store changes (E71).** The extension
   pins upstream Gufo; the Gufo branch `perf/glm53-expert-store` carries the
   store changes on upstream main (18,038-token prefill +11-13%, decode up to
   +2%) and is within 3% of the old fork pin everywhere. Upstream already has
   the startup and memory group (gufo-org/gufo#1961). On the branch, with
   their gain on GLM:
   - gufo-org/gufo#2017, decode eviction keeps size classes: decode +1.3%,
     short-prompt prefill +1.5%; ds41 decode +2.4%.
   - Wide prefetch merge (fork branch `perf/expert-store-wide-merge`):
     18,038-token prefill +7.4%; ds41 neutral.
   - APU group (coherent tables, routes and split, admission copies on their
     own stream): decode +0.7%; ds41 neutral.
   - Two-stage piece readiness (`Store::Prepare(..., eager_pieces)`,
     `Store::WaitDeferred`, `GUFO_EXPERT_STORE_EAGER_PIECES`): 1,686-token
     prefill +3.9%; ds41 neutral with a fitted cache, -2.8 to -4.4% on long
     prompts with a 40 GiB cache.
   - Host-staged wide prefetch (256-row host stage, 32-row device stage): its
     memory shrinks the cache (ds41 decode -0.9%, -3.1% with DSpark).
   - Direct-to-slot reads with an expert-tails file, plus deferred admission
     copies on the admission stream: DFlash2 decode +2.7%, short-prompt
     prefill +1-5%. Not measured apart; ds41 also streams with tails, so it
     needs ds41 numbers first.

   Changes that cost ds41 need a per-model store setting or a store the
   extension provides; that choice is the Gufo maintainers'. Dropped, no
   measurable effect: 8 MiB read tasks, blocking route wait over 16 tokens,
   split upload gating, the `GUFO_EXPERT_READ_WORKERS` /
   `GUFO_EXPERT_STAGE_TAILS` knobs (E40).
9. **[prefill] Cached experts' FFN during sliced-pass reads.** E70 covers
   single passes only; `PrepareExperts` prepares a whole 8,192-token sliced
   pass with no overlap callback, so every long prompt's reads still leave the
   GPU idle. Running the hit rows of every slice in that window needs the
   pass-wide FFN inputs; on upstream Gufo E70 gained -15% where it applies.
10. **[decode] Decode-side k-pool scorer.** `KpoolScoresKernel` scores
    decode and verify rows (8 or fewer) and does not use E72's tiles. It
    takes 6.0% of the decode kernel time at 53K tokens of context against
    1.6% at 13K, so its share grows with context.
11. **[spec] Screen GEMV bandwidth.** `ScreenGemvKernel` reads the 151 MiB
    2-bit head copy in 1.125 ms, 141 GB/s against a read ceiling near
    245 GB/s. At the ceiling a draft saves about 0.5 ms more. `UD-Q2_K_XL`'s
    head is Q4_K, which the screen does not take yet.

Done (E39 sampled drafts, penalty-aware
drafts, draft width policy; E40 read concurrency, staged reads; E41 base vs
Bartowski IQ3_XXS acceptance; E42 seed ranking, 13% slower and not kept; E43
draft screening head; E44 eviction rules, no change; E45 verify
width costs, no change; E46 longer streamed passes, not changed; E47 BF16 matvec already at
bandwidth; E48 fused mHC coefficients, +0.24%; E49 learned acceptance model, greedy
+1.2%; E50 per-drive read stats, tails share 0.566, greedy +2.5%; E51 blk.45
experts resident and a ranked seed, greedy +4.8%, sampled +2.7%; E52 graph
capture, nothing host-bound to capture; E53 prefill cache chunking, already
right; E54 traces; E58 DFly2-B6 drafter, 5% slower than MTP; E59 DFlash2
drafter, Bartowski IQ3_XXS greedy +7.4%, sampled +5.1% over MTP; E60 its block
pricing and sampled proposals, no gain; E61 DFlash2 WMMA 2-bit screening
head, fused KV and learned acceptance model, +2.9% greedy / +3.9% sampled
over E59, +7.1% / +7.9% over MTP; E70 cached experts' FFN during
single-pass prompt reads, -3.5% short-prompt prefill; E71 upstream Gufo
pin and the `perf/glm53-expert-store` branch; E72 prefill k-pool scorer
tiles, +6.0% prefill at 53K tokens; E73 draft screen for a Q6_K head, MTP
decode +2.1-2.9%). Not done:
device-side logits and draws (ds41 E12/E50/E88/E137), since host
verification costs ~0.7 ms of a ~15 ms verify row here (E39).

Dropped: DFly2-B6 (E58: Q4_K, 5.47 GiB, opt-in `--dfly-model`; prose
acceptance no better than MTP's, the smaller expert cache costs 5% on base
and Bartowski IQ3_XXS).
