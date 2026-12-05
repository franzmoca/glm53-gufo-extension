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

1. **[spec] Wider verification for prompt-lookup copies.** `kVerifyMax` is 8;
   ds41 E15 verifies up to 16 rows for long copies (repeated-source rename
   +15.6%). Helps code edits that copy the prompt. A verify row costs ~15 ms
   here (E39), so only long, likely copies pay.
2. **[kernels] Fewer launches.** ~1,300 launches per token at ~2-3 µs gap each
    (ds41 E101: 2-3.4% of a step). Fuse the mHC chain (`MatvecF32Wide`,
    `HcCoeffs`, `HcPreNormHalf`, `HcPostNorm`) and the router + route, as
    ds41 E141 (+0.3-1.6%).
3. **[spec] Learned acceptance head.** ds41 E11: greedy +13.07%, sampled -1.0%.
    Mostly for greedy use; E39's policy already calibrates acceptance by
    draft confidence.
4. **[kernels] `attn_v_b` BF16 matvec and multi-row small kernels.** 95 µs x
    11 per token at ~177 GB/s, `attn_k_b` of the same size takes 56 µs; ~0.4
    ms per token. In verify passes the BF16 wave matvecs (2.8 -> 6.4 ms a
    pass), KDA decode (1.4 -> 3.2) and F32 wide matvecs (2.1 -> 3.8) grow
    nearly linearly with rows (E45).
5. **[spec] Concurrent sessions.** One joint verification and one drafter pass
    for all sessions (ds41 E14, E27, E42: C4/C8 +20-60%). Only with
    `--sessions` above 1.
6. **[prefill] Last-level-cache chunking.** Sweep large prefill projections in
    chunks that stay in the 32 MiB MALL (ds41 E108, E109: fresh 15-24K
    prompts -1.1 to -2.1%).
7. **[prefill] Larger prompt passes when streamed.** ds41 E134: prompts with at
    least 8,192 uncached tokens in 4,096-row passes, -5% on 18-21K prompts.
8. **[spec] Recalibrate or self-distill the MTP head for Bartowski IQ3_XXS.** Refit its input
   projection on Bartowski IQ3_XXS hidden states (as a third-party DFlash2 drafter
   refit DFlash2's `fc` by ridge regression), or train it on Bartowski IQ3_XXS's own
   generations. E41: Bartowski IQ3_XXS's head predicts Bartowski IQ3_XXS as well as base's predicts
   base (prose 52-57% on both), so only training on prose can help; that drafter
   reports prose acceptance ~0.33 after a refit.
9. **[spec] Block drafter (DFlash2 / DSpine) with the ds41 policy.** ds41's DSpark
   on streamed `UD-IQ2_XXS` gives 1.22x chat, 1.64x code and long documents
   (E141), about what MTP gives Bartowski IQ3_XXS now. Needs a GGUF conversion, taps of
   layers 5, 14, 24, 33, 42, blocks of at most `kVerifyMax`, item 8 and
   E39's width policy. Both drafter cards report weak prose acceptance.

Done (E39 sampled drafts, penalty-aware
drafts, draft width policy; E40 read concurrency, staged reads; E41 base vs
Bartowski IQ3_XXS acceptance; E42 seed ranking, 13% slower and not kept; E43
draft screening head; E44 eviction rules, no change; E45 verify
width costs, no change). Not done:
device-side logits and draws (ds41 E12/E50/E88/E137), since host
verification costs ~0.7 ms of a ~15 ms verify row here (E39).

Dropped for now: DFly2-B6 (10B parameters, ~20 GB in BF16, would shrink the
expert cache).
