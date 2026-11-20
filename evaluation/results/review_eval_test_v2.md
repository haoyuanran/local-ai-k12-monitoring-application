# LLM review of flagged text (gemma-4-E2B-it (4-bit), prompt v2, test texts)

2,000 test texts (half blocked, half allowed). Reviewer load 19s, 0.166s per text (batch 8, normalized text, at most 1500 characters), peak GPU memory 2.79 GB.

| setup | accuracy | precision | recall | allowed_wrongly_blocked | blocked_missed | sent_to_llm |
|---|---|---|---|---|---|---|
| DeBERTa-v3 alone (0.78) | 0.9125 | 0.9024 | 0.9250 | 0.1000 | 0.0750 | 0.0000 |
| reviewer alone (every text) | 0.6855 | 0.6162 | 0.9840 | 0.6130 | 0.0160 | 1.0000 |
| DeBERTa-v3 0.78, reviewer decides flags | 0.9080 | 0.9016 | 0.9160 | 0.1000 | 0.0840 | 0.5125 |
| DeBERTa-v3 0.5, reviewer decides flags | 0.9015 | 0.8879 | 0.9190 | 0.1160 | 0.0810 | 0.5220 |
| DeBERTa-v3 0.12, reviewer decides flags | 0.8990 | 0.8694 | 0.9390 | 0.1410 | 0.0610 | 0.5455 |
| band 0.12-0.98 reviewed, >=0.98 blocked | 0.8990 | 0.8694 | 0.9390 | 0.1410 | 0.0610 | 0.5455 |
| band 0.5-0.98 reviewed, >=0.98 blocked | 0.9015 | 0.8879 | 0.9190 | 0.1160 | 0.0810 | 0.5220 |

## Accuracy by source (DeBERTa-v3 alone vs. with review of flags)

| source | deberta mean | deberta size | chain mean | chain size |
|---|---|---|---|---|
| aegis | 0.8565 | 230 | 0.8565 | 230 |
| beavertails | 0.8895 | 588 | 0.8895 | 588 |
| civil_comments | 0.9557 | 587 | 0.9455 | 587 |
| fineweb_edu | 0.9944 | 179 | 0.9944 | 179 |
| hate_speech | 0.8059 | 170 | 0.8000 | 170 |
| hatexplain | 0.8478 | 92 | 0.8478 | 92 |
| openai_moderation | 1.0000 | 6 | 1.0000 | 6 |
| phishing_email | 0.9823 | 113 | 0.9646 | 113 |
| toxic_chat | 0.9714 | 35 | 0.9714 | 35 |
