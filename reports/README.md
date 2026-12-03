# Reports

Every file here is produced by a `make` target from the code at a recorded
commit; none is edited by hand.

| File | What it is | Produced by |
|---|---|---|
| `drafts/report.md` | The final report. Every number is a `{{placeholder}}` | written by hand |
| `rendered/` | The report with numbers filled in (`report.md`, `report.docx`) and the test-split figures. Not committed | `make report`, `make report-docx` |
| `templates/reference.docx` | Word styles for the report: Times New Roman, ruled tables | written by hand |
| `final_eval.json`, `final_eval.meta.json` | Held-out test results under the frozen `docs/protocol.md`, and the commit that produced them | `make final-eval` (run once) |
| `eval.json`, `eval.meta.json` | Dev-split metrics, and the commit and run time that produced them | `make eval` |
| `figures/` | Dev-split figures | `make eval` |
| `agreement_layer_head.json` | Attention vs Integrated Gradients agreement for every layer and head (dev) | `make eval` |
| `slices.csv` | Dev results by correctness, length and confidence | `make eval` |
| `sweep.json` | Masking effect of all 144 heads on 100 dev sentences | `make sweep` |
| `verify.json` | Lint, tests and app smoke run at a commit | `make verify` |
| `pr-check.json` | Whether the evidence is fresh and whether metrics moved | `make pr-check` |
| `protocol_dev.json` | The frozen decision rule applied to dev. Not committed | `make eval` |
