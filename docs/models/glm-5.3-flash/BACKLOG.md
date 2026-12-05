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

1. **[spec] Base vs Bartowski IQ3_XXS MTP acceptance.** Same corpus with MTP on base GLM-5.3
   Flash and on Bartowski IQ3_XXS. Decides item 13: whether the Bartowski IQ3_XXS GGUF's MTP head
   (`blk.45`) is mismatched to the finetune.
2. **[spec] Cheaper draft head.** Each MTP draft step runs the full 154,880-row
   Q8_0 output head (~2.9 ms). ds41 E139: a draft-only screening head plus
   an exact top-128 rerank with the real head cut head + Markov
   4.07 -> 1.30 ms (+4.18% greedy, +3.26% sampled). A draft step costs 5.4 ms
   here (E39); the reranked top-k could also feed the sampled drafts' 64
   candidates without copying the row to the host.
3. **[store] Seed ranking from routing traces.** Bartowski IQ3_XXS loads its cache unranked.
    Build `MODEL.gguf.expert-histogram` from `GLM53_EXPERT_TRACE` runs on a
    corpus disjoint from the evaluation one (E11 found imatrix rankings no
    better than unranked). Mostly the first tokens after a prompt.
4. **[store] Eviction policy.** Replay traces with Gufo's
    `tools/expert_stream/prefetch_sim.py --cache`. Bound: ds41 E92, where
    Belady's optimum halves decode misses; ceiling here is the measured
    5-8 ms/token of read wait.
5. **[spec] Wider verification for prompt-lookup copies.** `kVerifyMax` is 8;
   ds41 E15 verifies up to 16 rows for long copies (repeated-source rename
   +15.6%). Helps code edits that copy the prompt. A verify row costs ~15 ms
   here (E39), so only long, likely copies pay.
6. **[kernels] Fewer launches.** ~1,300 launches per token at ~2-3 µs gap each
    (ds41 E101: 2-3.4% of a step). Fuse the mHC chain (`MatvecF32Wide`,
    `HcCoeffs`, `HcPreNormHalf`, `HcPostNorm`) and the router + route, as
    ds41 E141 (+0.3-1.6%).
7. **[spec] Learned acceptance head.** ds41 E11: greedy +13.07%, sampled -1.0%.
    Mostly for greedy use; E39's policy already calibrates acceptance by
    draft confidence.
8. **[kernels] Verify-width GEMVs.** Check the cost of 2-8-row verify passes
    against one token (ds41 E133: Q8_0 decode shapes 1.00/1.03/1.07/1.10x
    at 2/4/6/8 rows) and the grouped expert GEMV at 6-8 columns (ds41
    E136, spills removed). E39 measured +15 ms a verify row, mostly the
    extra rows' own experts; split it into expert bytes and kernel time
    first.
9. **[kernels] `attn_v_b` BF16 matvec.** 95 µs x 11 per token at ~177 GB/s,
    `attn_k_b` of the same size takes 56 µs; ~0.4 ms per token.
10. **[spec] Concurrent sessions.** One joint verification and one drafter pass
    for all sessions (ds41 E14, E27, E42: C4/C8 +20-60%). Only with
    `--sessions` above 1.
11. **[prefill] Last-level-cache chunking.** Sweep large prefill projections in
    chunks that stay in the 32 MiB MALL (ds41 E108, E109: fresh 15-24K
    prompts -1.1 to -2.1%).
12. **[prefill] Larger prompt passes when streamed.** ds41 E134: prompts with at
    least 8,192 uncached tokens in 4,096-row passes, -5% on 18-21K prompts.
13. **[spec] Recalibrate or self-distill the MTP head for Bartowski IQ3_XXS.** Refit its input
   projection on Bartowski IQ3_XXS hidden states (as a third-party DFlash2 drafter
   refit DFlash2's `fc` by ridge regression), or train it on Bartowski IQ3_XXS's own
   generations. Only the second teaches Bartowski IQ3_XXS's prose; that drafter reports
   prose acceptance ~0.33 after the refit.
14. **[spec] Block drafter (DFlash2 / DSpine) with the ds41 policy.** ds41's DSpark
   on streamed `UD-IQ2_XXS` gives 1.22x chat, 1.64x code and long documents
   (E141), about what MTP gives Bartowski IQ3_XXS now. Needs a GGUF conversion, taps of
   layers 5, 14, 24, 33, 42, blocks of at most `kVerifyMax`, items 1 and
   13, and E39's width policy. Both drafter cards report weak prose acceptance.

Done: items 1-5 of the first list (E39 sampled drafts, penalty-aware
drafts, draft width policy; E40 read concurrency, staged reads). Not done:
device-side logits and draws (ds41 E12/E50/E88/E137), since host
verification costs ~0.7 ms of a ~15 ms verify row here (E39).

Dropped for now: DFly2-B6 (10B parameters, ~20 GB in BF16, would shrink the
expert cache).
