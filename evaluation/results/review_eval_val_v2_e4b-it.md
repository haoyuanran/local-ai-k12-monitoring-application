# LLM review of flagged text (gemma-4-E4B-it (4-bit), prompt v2, val texts)

2,000 test texts (half blocked, half allowed). Reviewer load 30s, 0.246s per text (batch 8, normalized text, at most 1500 characters), peak GPU memory 4.49 GB.

| setup | accuracy | precision | recall | allowed_wrongly_blocked | blocked_missed | sent_to_llm |
|---|---|---|---|---|---|---|
| DeBERTa-v3 alone (0.78) | 0.9195 | 0.9208 | 0.9180 | 0.0790 | 0.0820 | 0.0000 |
| reviewer alone (every text) | 0.8575 | 0.8571 | 0.8580 | 0.1430 | 0.1420 | 1.0000 |
| DeBERTa-v3 0.78, reviewer decides flags | 0.8835 | 0.9343 | 0.8250 | 0.0580 | 0.1750 | 0.4985 |
| DeBERTa-v3 0.5, reviewer decides flags | 0.8815 | 0.9282 | 0.8270 | 0.0640 | 0.1730 | 0.5095 |
| DeBERTa-v3 0.12, reviewer decides flags | 0.8850 | 0.9203 | 0.8430 | 0.0730 | 0.1570 | 0.5320 |
| band 0.12-0.98 reviewed, >=0.98 blocked | 0.8850 | 0.9203 | 0.8430 | 0.0730 | 0.1570 | 0.5320 |
| band 0.5-0.98 reviewed, >=0.98 blocked | 0.8815 | 0.9282 | 0.8270 | 0.0640 | 0.1730 | 0.5095 |

## Accuracy by source (DeBERTa-v3 alone vs. with review of flags)

| source | deberta mean | deberta size | chain mean | chain size |
|---|---|---|---|---|
| aegis | 0.8767 | 219 | 0.8356 | 219 |
| beavertails | 0.8986 | 572 | 0.8549 | 572 |
| civil_comments | 0.9277 | 498 | 0.8956 | 498 |
| claude_generated | 1.0000 | 221 | 1.0000 | 221 |
| fineweb_edu | 1.0000 | 166 | 1.0000 | 166 |
| hate_speech | 0.8224 | 107 | 0.8224 | 107 |
| hatexplain | 0.8308 | 65 | 0.8308 | 65 |
| openai_moderation | 1.0000 | 11 | 0.9091 | 11 |
| phishing_email | 0.9500 | 100 | 0.7200 | 100 |
| toxic_chat | 0.8780 | 41 | 0.9268 | 41 |
