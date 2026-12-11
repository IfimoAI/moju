# Provenance retrospective — Moju 2.8.0 and 2.9.0

Technical record of release-tag reproduction for gated SHIP/DROP decisions
flagged as uncommitted or wrong-SHA. Released packages and tags are unchanged.
Reproduction used detached checkouts of `13cc5d7` (`v2.8.0`) and `cd3cce3`
(`v2.9.0`).

## Summary table

| Decision | Ledger type | Reproduction | Results doc |
|----------|-------------|--------------|-------------|
| 2.8.0 BC/IC SHIP (#75) | Commit-order slippage (impl+metrics+results first landed together); redesign after 2.7 DROP was registered before this gate | **reproduced** — noisy FAR 2/210 = 0.00952 | [`docs/design/2.8.0-item2-results.md`](../design/2.8.0-item2-results.md) |
| 2.8.0 conservation v1 DROP (#76) | Post-failure / scoring-rule correction (either-sign exploratory → strict re-score) | **not reproducible on release tag (superseded by v2→v3)** — see below | [`docs/design/2.8.0-item3-results.md`](../design/2.8.0-item3-results.md) |
| 2.8.0 conservation v2 SHIP (#76 / #81) | Post-v1 redesign, pre-registered; commit-order slippage | **verdict-same, metrics-differ** (gated criteria identical; report-only low-amp drift) | [`docs/design/2.8.0-item3-v2-results.md`](../design/2.8.0-item3-v2-results.md) |
| 2.8.0 conservation v3 SHIP | Committed-code gate (excluded from suspect set) | Not reclassified | [`docs/design/2.8.0-item3-v3-results.md`](../design/2.8.0-item3-v3-results.md) |
| 2.9.0 Items 1–3 SHIP/DROP | Commit-clean item gates | Not in suspect set | [`2.9.0-item1`](../design/2.9.0-item1-results.md) · [`item2`](../design/2.9.0-item2-results.md) · [`item3`](../design/2.9.0-item3-results.md) |
| 2.9.0 Phase-3 regression | Commit-order slippage (dirty integration tree; no regression-driven retune) | **reproduced** on `cd3cce3` (parity, Path A 93.42%, Burgers byte-identical) | Release handoff / case-study record |

## Conservation v1 classification

The v1 RMS-only path and its strict DROP harness (seeds 1601–1690; 2D noisy
ge3 = 0.933) live on archive tip `b38f80a`, which is **not** an ancestor of
`v2.8.0`. Release `13cc5d7` ships **v3** only (dual mean∨RMS + Šidák;
seeds 2301+). Running the conservation generator or section-3 tests on the
release tag therefore exercises v3 (or a v2-labeled script importing v3 tests),
not v1.

**Classification:** not reproducible on release tag (superseded by v2, then v3).

What was rerun instead: historical v1 harness checked out from `b38f80a` onto a
detached `13cc5d7` tree for forensics; under that mix the later library behavior
does not match the published DROP. The published DROP remains the record for the
archived v1 candidate. Shipped conservation is v3
([`2.8.0-item3-v3-results.md`](../design/2.8.0-item3-v3-results.md)).

## Draft correction note (record only)

Retrospective provenance: primary 2.8.0 BC/IC and conservation v1/v2 decisions
were evaluated before the commits that first contained their implementation and
results (commit-order slippage), with v1 also involving a post-exploratory
strict re-score. Rechecking registered fixtures on final release SHA `13cc5d7`
reproduces BC/IC SHIP exactly; conservation v2 remains SHIP with unchanged gate
metrics and report-only low-amplitude differences; conservation v1 is **not
reproducible on the release tag** because that tag ships v3 and the v1 path is
archived. The 2.9.0 Phase-3 gate originally ran on a dirty integration tree, but
rerunning it on `cd3cce3` reproduces all published regression results. The
2.9.0 item-level SHIP/DROP runs were commit-clean.
