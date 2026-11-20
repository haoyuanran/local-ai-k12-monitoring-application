# LLM review of flagged text (gemma-4-E2B-it (4-bit))

2,000 test texts (half blocked, half allowed). Reviewer load 19s, 0.115s per text (batch 8, normalized text, at most 1500 characters), peak GPU memory 2.69 GB.

| setup | accuracy | precision | recall | allowed_wrongly_blocked | blocked_missed | sent_to_llm |
|---|---|---|---|---|---|---|
| DeBERTa-v3 alone (0.78) | 0.9125 | 0.9024 | 0.9250 | 0.1000 | 0.0750 | 0.0000 |
| reviewer alone (every text) | 0.8445 | 0.8235 | 0.8770 | 0.1880 | 0.1230 | 1.0000 |
| DeBERTa-v3 0.78, reviewer decides flags | 0.8820 | 0.9226 | 0.8340 | 0.0700 | 0.1660 | 0.5125 |
| DeBERTa-v3 0.5, reviewer decides flags | 0.8780 | 0.9127 | 0.8360 | 0.0800 | 0.1640 | 0.5220 |
| DeBERTa-v3 0.12, reviewer decides flags | 0.8785 | 0.9022 | 0.8490 | 0.0920 | 0.1510 | 0.5455 |
| band 0.12-0.98 reviewed, >=0.98 blocked | 0.8785 | 0.9022 | 0.8490 | 0.0920 | 0.1510 | 0.5455 |
| band 0.5-0.98 reviewed, >=0.98 blocked | 0.8780 | 0.9127 | 0.8360 | 0.0800 | 0.1640 | 0.5220 |

## Accuracy by source (DeBERTa-v3 alone vs. with review of flags)

| source | deberta mean | deberta size | chain mean | chain size |
|---|---|---|---|---|
| aegis | 0.8565 | 230 | 0.8478 | 230 |
| beavertails | 0.8895 | 588 | 0.8656 | 588 |
| civil_comments | 0.9557 | 587 | 0.8927 | 587 |
| fineweb_edu | 0.9944 | 179 | 0.9944 | 179 |
| hate_speech | 0.8059 | 170 | 0.8118 | 170 |
| hatexplain | 0.8478 | 92 | 0.8478 | 92 |
| openai_moderation | 1.0000 | 6 | 1.0000 | 6 |
| phishing_email | 0.9823 | 113 | 0.9027 | 113 |
| toxic_chat | 0.9714 | 35 | 0.9714 | 35 |
