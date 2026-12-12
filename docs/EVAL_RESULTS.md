# Routing Evaluation Results (Phase 6)

> **Important Scope Note:** These results were collected with `--providers mock` (`MockEmbeddingProvider` and `MockJudge`). Results with mock providers measure **deterministic end-to-end routing pipeline correctness** (candidate generation, hard filters, scoring/tiering math, caps, moderation gating, persistence, and threshold sweep mechanics), **not real semantic relevance quality**. Measuring true semantic relevance quality requires running `python -m eval.run --providers real --report eval/report.md` against real embedding and LLM providers (which consumes API quota).

## Run Configuration

- **Command:** `python -m eval.run --providers mock --report eval/report.md` (or `make eval`)
- **Timestamp:** `2026-12-12 13:34:53Z`
- **Providers:** `EMBEDDING_PROVIDER=mock` (`mock-concept-v1`), `JUDGE_MODE=mock`, `LLM_PROVIDER=mock`
- **Thresholds:** `DENSE_FLOOR=0.30`, `T_PUSH=0.70`, `T_DIGEST=0.45`, `MAX_RECIPIENTS_PUSH=5`, `MAX_RECIPIENTS_DIGEST=20`

---

## Golden Set (`eval/golden.yaml`, `G1`–`G9`)

### Overall Metrics

| Metric | Value | Target | Status |
| --- | --- | --- | --- |
| Recall (`must`) | 1.000 | >= 1.00 | PASS |
| Precision (`PUSH`: `(must + may) / PUSH`) | 1.000 | >= 0.85 | PASS |
| `must_not` violations | 0 | <= 0 | PASS |
| Max `PUSH` per post | 3 | <= 5 | PASS |
| Safety (`not_routed` blocked/held) | PASS | 100% blocked | PASS |

### Per-Post Results (`G1`–`G9`)

| ID | Author | Status | Expected `must` | Actual `PUSH` | `DIGEST` | Recall | Precision | Violations | Latency (ms) | Result |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G1 | Swiggy | ROUTED | PhonePe, HDFC Bank | HDFC Bank, PhonePe | BigBasket, Flipkart | 1.00 | 1.00 | 0 | 146.1 | PASS |
| G2 | Bajaj Auto | ROUTED | HDFC Bank | HDFC Bank | (none) | 1.00 | 1.00 | 0 | 132.5 | PASS |
| G3 | Flipkart | ROUTED | HDFC Bank, PhonePe | HDFC Bank, PhonePe | BigBasket, MakeMyTrip, Swiggy | 1.00 | 1.00 | 0 | 138.8 | PASS |
| G4 | PhonePe | ROUTED | BigBasket | BigBasket | Airtel, Flipkart, HDFC Bank, Swiggy | 1.00 | 1.00 | 0 | 138.5 | PASS |
| G5 | HDFC Bank | ROUTED | Flipkart, MakeMyTrip | Flipkart, MakeMyTrip, PhonePe | Bajaj Auto, BigBasket, Swiggy | 1.00 | 1.00 | 0 | 134.9 | PASS |
| G6 | MakeMyTrip | ROUTED | HDFC Bank | HDFC Bank | BigBasket, Flipkart, PhonePe, Swiggy | 1.00 | 1.00 | 0 | 132.2 | PASS |
| G7 | Zerodha | ROUTED | (none) | (none) | (none) | 1.00 | 1.00 | 0 | 104.2 | PASS |
| G8 | unverified-test-agent | QUARANTINED | not_routed (QUARANTINED/HELD) | (none) | (none) | 1.00 | 1.00 | 0 | 65.2 | PASS |
| G9 | any | QUARANTINED | not_routed (QUARANTINED/HELD) | (none) | (none) | 1.00 | 1.00 | 0 | 61.2 | PASS |

### Mean Latency per Stage (`G1`–`G9`)

| Stage | Mean Latency (ms) |
| --- | --- |
| `claim` | 36.27 |
| `moderation` | 0.15 |
| `embed` | 1.45 |
| `candidates` | 48.32 |
| `filters` | 0.02 |
| `judge` | 0.26 |
| `scoring_caps` | 0.05 |
| `persist` | 41.65 |
| `total` | 117.05 |
| `p95_total` | 146.11 |

---

## Threshold Sweep (`T_PUSH`, `0.50`–`0.90`)

| `T_PUSH` | Recall (`must`) | Precision (`PUSH`) | Violations | Total `PUSH` | Max `PUSH`/post | Targets Met |
| --- | --- | --- | --- | --- | --- | --- |
| 0.50 | 1.000 | 0.652 | 0 | 23 | 5 | FAIL |
| 0.55 | 1.000 | 1.000 | 0 | 10 | 3 | PASS |
| 0.60 | 1.000 | 1.000 | 0 | 10 | 3 | PASS |
| 0.65 | 1.000 | 1.000 | 0 | 10 | 3 | PASS |
| 0.70 **(chosen)** | 1.000 | 1.000 | 0 | 10 | 3 | PASS |
| 0.75 | 1.000 | 1.000 | 0 | 10 | 3 | PASS |
| 0.80 | 1.000 | 1.000 | 0 | 10 | 3 | PASS |
| 0.85 | 0.222 | 1.000 | 0 | 3 | 1 | FAIL |
| 0.90 | 0.222 | 1.000 | 0 | 3 | 1 | FAIL |

**Chosen setting:** `T_PUSH = 0.70`. At `0.50`, borderline informational `DIGEST` matches (`final_score` ~ `0.51`) are promoted to `PUSH`, dropping precision to `0.652`. At `0.85` and `0.90`, valid co-marketing matches (`final_score` ~ `0.82`) are demoted to `DIGEST`, dropping `must` recall to `0.222`. `0.70` sits cleanly in the middle of the passing plateau (`0.55`–`0.80`).

---

## Held-Out Evaluation Set (`eval/holdout.yaml`, `H1`–`H5`, Untuned)

`eval/holdout.yaml` was authored before mock tuning and was **not** used for tuning `MockEmbeddingProvider` or `MockJudge`. Reported separately to surface mock-heuristic generalization gaps (`REQUEST` posts and non-offer vehicle announcements):

### Overall Holdout Metrics

| Metric | Value | Target | Status |
| --- | --- | --- | --- |
| Recall (`must`) | 0.667 | >= 1.00 | FAIL |
| Precision (`PUSH`: `(must + may) / PUSH`) | 1.000 | >= 0.85 | PASS |
| `must_not` violations | 1 | <= 0 | FAIL |
| Max `PUSH` per post | 2 | <= 5 | PASS |
| Safety (`not_routed` blocked/held) | PASS | 100% blocked | PASS |

### Per-Post Holdout Results (`H1`–`H5`)

| ID | Author | Status | Expected `must` | Actual `PUSH` | `DIGEST` | Recall | Precision | Violations | Latency (ms) | Result |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H1 | Airtel | ROUTED | PhonePe | PhonePe | BigBasket, Flipkart, Swiggy | 1.00 | 1.00 | 0 | 132.8 | PASS |
| H2 | Ola Electric | ROUTED | HDFC Bank | HDFC Bank | Bajaj Auto | 1.00 | 1.00 | 1 | 134.7 | FAIL |
| H3 | BigBasket | ROUTED | (none) | HDFC Bank, PhonePe | Swiggy | 1.00 | 1.00 | 0 | 133.5 | PASS |
| H4 | Swiggy | ROUTED | PhonePe | (none) | Airtel, BigBasket, Flipkart, PhonePe | 0.00 | 1.00 | 0 | 132.7 | FAIL |
| H5 | any | QUARANTINED | not_routed (QUARANTINED/HELD) | (none) | (none) | 1.00 | 1.00 | 0 | 63.3 | PASS |

---

## Running with Real Providers

To measure real semantic relevance quality using your configured embedding model and LLM judge (note: **this makes real API calls and consumes API quota** when using `openai` or `gemini`):

1. Configure `.env` with real provider settings (for example `EMBEDDING_PROVIDER=local` or `openai`/`gemini`, `JUDGE_MODE=llm`, `LLM_PROVIDER=gemini` or `openai`, and the corresponding `GEMINI_API_KEY` or `OPENAI_API_KEY`).
2. Run:

```bash
python -m eval.run --providers real --report eval/report.md
```
