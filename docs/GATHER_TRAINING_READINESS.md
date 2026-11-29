# Gather first-party dataset readiness

Run only against an explicit export. The preparation script never invents examples and does not emit train/validation/test files unless every configured threshold and both point-in-time feature snapshots pass. Defaults are conservative and configurable on the command line: 100 users, 10,000 impressions, 1,000 positive rows, 100 reels, 20 creators, and 14 days of temporal coverage. These are initial operational gates, not statistical guarantees; evaluate uncertainty and temporal holdouts before promotion.

The preparation CLI accepts a single export format per input. Historical inputs use gather-labels-v1 without an ID schema. Current inputs pair gather-labels-v2 with gather-export-v2, use scoped pseudonyms consistently in IDs and feature snapshots, and retain requestKey for deterministic order. A scope is chosen by the exporter. Use only one authorized scope per input, because hashes cannot prove that two exports share a scope. The reader requires recommendation-time user and reel snapshots and creates approximately 80/10/10 chronological splits with equal timestamps kept together.

V2 readiness counts available positive like, follow, comment and share labels. Label and watch availability arrays are independent. An unavailable target remains masked and its stored placeholder carries no label meaning. The legacy V2 KuaiRand trainer refuses masked arrays. The first-party training path is separate and requires an explicit approved training run after readiness. Export reset and consent are enforced by Gather before export. Earlier exported copies need a separate retention decision.

PowerShell:

```powershell
node backend/scripts/export-reco-training-data.js exports/reco-training.jsonl
python A:\reels-recommender-m4\scripts\prepare_gather_dataset.py exports\reco-training.jsonl --output-dir data\gather\v1
```

Training and index generation must remain blocked until readiness is met. The exported pseudonymous keys are stable within this exporter, not a substitute for a feature vocabulary manifest.
