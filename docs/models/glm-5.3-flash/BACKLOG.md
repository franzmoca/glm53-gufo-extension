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

Replies are identical to AR in every arm, greedy and sampled. MTP gains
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

1. **[spec] Speculative sampling from the MTP distribution.** Sample the draft
   from q (MTP head) instead of its argmax, accept with `u * q(d) < p(d)`,
   resample from the residual on rejection (Gufo's
   `SamplingDistribution::SampleResidual`, as `QwenGpuExecutor` does).
   Acceptance becomes the overlap of p and q rather than p(argmax q), which
   targets sampled creative text. ds41 E2 (sampled proposals from the top
   eight, verified while q's best >= 0.6): +3.85% sampled. Sampled replies
   no longer match AR token for token; validation needs a distributional
   check.
2. **[spec] Draft width from measured costs.** Learn the plain-step cost and the
   verify cost per width and choose 0-4 drafts per step (ds41 E18 +3.76%,
   E87 code +4-6%, E99 chat +4-7%, E139 per-width `verify_ms[w]` with a
   per-row floor). Replaces the fixed `--mtp-drafts` / `GLM53_DRAFT_MIN_P`.
   Bounds: ds41 E64 (zero-draft cycles with perfect foresight: +1.5%
   greedy, +3.9% sampled), E116 and E117 (rejected width rules). Until
   then, 4 drafts with `min_p 0.8` measured +2.0% greedy / +3.3% sampled
   over the default in one run; needs ABBA before it becomes the default.
3. **[store] Per-drive read concurrency.** The 990 PRO (firmware 8B2QJXD7) caps
    at 4.91 GB/s once more than two independent reads are in flight
    (`fio` direct, `io_uring`): one sequential stream 7.14 GB/s, two 6.91,
    three 5.02; random 2 MiB reads 6.52 GB/s at queue depth 2, 4.91 at 4
    and 8; random 8 MiB 4.92 even at depth 2; random 16 MiB 7.13 at depth
    2. The raw block device gives the same numbers (not the filesystem);
    power state (PS0-2 all 9.61 W) and thermals are ruled out. The drive
    serves detected sequential streams at ~7.1 GB/s and everything else at
    a flat 4.91 GB/s. Detection counts commands: forward 8 MiB reads with
    2 MiB gaps run 7.08 GB/s with 256-512 KiB commands (`max_sectors_kb`)
    and 4.91 with 1-2 MiB commands; at most ~2 streams are tracked (random
    2 MiB at depth 8 stays 4.91 at any command size). The store
    reads each miss's three GGUF heads (~1.6-2.2 MB each, scattered) with
    up to 8 readers, the capped pattern. The tails drive (KIOXIA) shows no
    depth penalty (random 2 MiB 5.15 GB/s at depth 2 and 8). Options: cap
    the reads in flight per file (2 on the GGUF drive); repack so an
    expert's three heads are adjacent (one region per miss, as the tails
    already are); `max_sectors_kb` 512 on the GGUF drive for forward
    sweeps such as the seed. Measure the store's per-drive rate, then
    revisit the 50% `--head` split. Expected: a single miss's three heads
    are already three reads in flight, so every miss is in the capped
    regime. With the 50% split the slower drive bounds each read:
    ~9.8 GB/s combined now, ~+10-20% with the cap, up to ~12.4 GB/s
    (+26%) with a rebalanced split. Warm decode waits 5-8 ms/token on
    reads (~2-4% of decode to gain); more after a new prompt or topic
    (91-93% hits, 150-200 MiB/token), in prefill misses and in the seed
    (104.8 GiB in 34 s). Applies to AR and MTP. Side findings:
    APST puts the 990 PRO in PS3/PS4 (exit 3.5/22.2 ms) between reads; the
    KIOXIA logged 30 thermal-throttle events (91 s).
4. **[store] Re-test direct-to-slot reads.** The fork reads every admitted miss
    into its slot when tails are attached (E32). ds41 E120 measured the same
    change slower (+1.2% replies, +1.8% agent replay) than staging the
    first 64 rows; repeat the comparison on Bartowski IQ3_XXS.
5. **[spec] Request penalties in the drafts.** `DraftMtp` takes the argmax of raw
   MTP logits (`glm53_draft_argmax`); repetition, frequency and presence
   penalties change the target's choice but not the draft's. Replies stay
   identical.
6. **[spec] Base vs Bartowski IQ3_XXS MTP acceptance.** Same corpus with MTP on base GLM-5.3
   Flash and on Bartowski IQ3_XXS. Decides item 7: whether the Bartowski IQ3_XXS GGUF's MTP head
   (`blk.45`) is mismatched to the finetune.
7. **[spec] Recalibrate or self-distill the MTP head for Bartowski IQ3_XXS.** Refit its input
   projection on Bartowski IQ3_XXS hidden states (as a third-party DFlash2 drafter
   refit DFlash2's `fc` by ridge regression), or train it on Bartowski IQ3_XXS's own
   generations. Only the second teaches Bartowski IQ3_XXS's prose; that drafter reports
   prose acceptance ~0.33 after the refit.
8. **[spec] Cheaper draft head.** Each MTP draft step runs the full 154,880-row
   Q8_0 output head (~2.9 ms). ds41 E139: a draft-only screening head plus
   an exact top-128 rerank with the real head cut head + Markov
   4.07 -> 1.30 ms (+4.18% greedy, +3.26% sampled). The reranked top-k also
   gives item 1 its q distribution.
9. **[spec] Logits and draws on the device.** Verify copies every row's full
   logits to the host and samples there. ds41 E12 (sampled verification
   draws on the device, +1.99%, identical outputs), E50 (device argmax),
   E88 (device top-p totals, sampled +2-4%), E137 (lazy logits download),
   E131 (grammar-constrained draws on the device, for tool calls).
10. **[spec] Block drafter (DFlash2 / DSpine) with the ds41 policy.** ds41's DSpark
   on streamed `UD-IQ2_XXS` gives 1.22x chat, 1.64x code and long documents
   (E141), about what MTP gives Bartowski IQ3_XXS now. Needs a GGUF conversion, taps of
   layers 5, 14, 24, 33, 42, blocks of at most `kVerifyMax`, and items 2, 6
   and 7. Both drafter cards report weak prose acceptance.
11. **[store] Seed ranking from routing traces.** Bartowski IQ3_XXS loads its cache unranked.
    Build `MODEL.gguf.expert-histogram` from `GLM53_EXPERT_TRACE` runs on a
    corpus disjoint from the evaluation one (E11 found imatrix rankings no
    better than unranked). Mostly the first tokens after a prompt.
12. **[store] Eviction policy.** Replay traces with Gufo's
    `tools/expert_stream/prefetch_sim.py --cache`. Bound: ds41 E92, where
    Belady's optimum halves decode misses; ceiling here is the measured
    5-8 ms/token of read wait.
13. **[spec] Wider verification for prompt-lookup copies.** `kVerifyMax` is 8;
   ds41 E15 verifies up to 16 rows for long copies (repeated-source rename
   +15.6%). Helps code edits that copy the prompt.
14. **[kernels] Fewer launches.** ~1,300 launches per token at ~2-3 µs gap each
    (ds41 E101: 2-3.4% of a step). Fuse the mHC chain (`MatvecF32Wide`,
    `HcCoeffs`, `HcPreNormHalf`, `HcPostNorm`) and the router + route, as
    ds41 E141 (+0.3-1.6%).
15. **[spec] Learned acceptance head.** ds41 E11: greedy +13.07%, sampled -1.0%.
    Mostly for greedy use.
16. **[kernels] Verify-width GEMVs.** Check the cost of 2-8-row verify passes
    against one token (ds41 E133: Q8_0 decode shapes 1.00/1.03/1.07/1.10x
    at 2/4/6/8 rows) and the grouped expert GEMV at 6-8 columns (ds41
    E136, spills removed).
17. **[kernels] `attn_v_b` BF16 matvec.** 95 µs x 11 per token at ~177 GB/s,
    `attn_k_b` of the same size takes 56 µs; ~0.4 ms per token.
18. **[spec] Concurrent sessions.** One joint verification and one drafter pass
    for all sessions (ds41 E14, E27, E42: C4/C8 +20-60%). Only with
    `--sessions` above 1.
19. **[prefill] Last-level-cache chunking.** Sweep large prefill projections in
    chunks that stay in the 32 MiB MALL (ds41 E108, E109: fresh 15-24K
    prompts -1.1 to -2.1%).
20. **[prefill] Larger prompt passes when streamed.** ds41 E134: prompts with at
    least 8,192 uncached tokens in 4,096-row passes, -5% on 18-21K prompts.

Dropped for now: DFly2-B6 (10B parameters, ~20 GB in BF16, would shrink the
expert cache).
