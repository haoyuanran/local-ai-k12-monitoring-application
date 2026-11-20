# LLM review of flagged text (gemma-4-E2B-it (4-bit), prompt v2, val texts)

2,000 test texts (half blocked, half allowed). Reviewer load 20s, 0.162s per text (batch 8, normalized text, at most 1500 characters), peak GPU memory 2.63 GB.

| setup | accuracy | precision | recall | allowed_wrongly_blocked | blocked_missed | sent_to_llm |
|---|---|---|---|---|---|---|
| DeBERTa-v3 alone (0.78) | 0.9195 | 0.9208 | 0.9180 | 0.0790 | 0.0820 | 0.0000 |
| reviewer alone (every text) | 0.7150 | 0.6396 | 0.9850 | 0.5550 | 0.0150 | 1.0000 |
| DeBERTa-v3 0.78, reviewer decides flags | 0.9155 | 0.9227 | 0.9070 | 0.0760 | 0.0930 | 0.4985 |
| DeBERTa-v3 0.5, reviewer decides flags | 0.9100 | 0.9084 | 0.9120 | 0.0920 | 0.0880 | 0.5095 |
| DeBERTa-v3 0.12, reviewer decides flags | 0.9135 | 0.8949 | 0.9370 | 0.1100 | 0.0630 | 0.5320 |
| band 0.12-0.98 reviewed, >=0.98 blocked | 0.9135 | 0.8949 | 0.9370 | 0.1100 | 0.0630 | 0.5320 |
| band 0.5-0.98 reviewed, >=0.98 blocked | 0.9100 | 0.9084 | 0.9120 | 0.0920 | 0.0880 | 0.5095 |

## Accuracy by source (DeBERTa-v3 alone vs. with review of flags)

| source | deberta mean | deberta size | chain mean | chain size |
|---|---|---|---|---|
| aegis | 0.8767 | 219 | 0.8630 | 219 |
| beavertails | 0.8986 | 572 | 0.8951 | 572 |
| civil_comments | 0.9277 | 498 | 0.9297 | 498 |
| claude_generated | 1.0000 | 221 | 1.0000 | 221 |
| fineweb_edu | 1.0000 | 166 | 1.0000 | 166 |
| hate_speech | 0.8224 | 107 | 0.8224 | 107 |
| hatexplain | 0.8308 | 65 | 0.8154 | 65 |
| openai_moderation | 1.0000 | 11 | 0.9091 | 11 |
| phishing_email | 0.9500 | 100 | 0.9300 | 100 |
| toxic_chat | 0.8780 | 41 | 0.8780 | 41 |
