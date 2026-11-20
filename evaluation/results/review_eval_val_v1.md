# LLM review of flagged text (gemma-4-E2B-it (4-bit), prompt v1, val texts)

2,000 test texts (half blocked, half allowed). Reviewer load 21s, 0.112s per text (batch 8, normalized text, at most 1500 characters), peak GPU memory 2.53 GB.

| setup | accuracy | precision | recall | allowed_wrongly_blocked | blocked_missed | sent_to_llm |
|---|---|---|---|---|---|---|
| DeBERTa-v3 alone (0.78) | 0.9195 | 0.9208 | 0.9180 | 0.0790 | 0.0820 | 0.0000 |
| reviewer alone (every text) | 0.8325 | 0.8140 | 0.8620 | 0.1970 | 0.1380 | 1.0000 |
| DeBERTa-v3 0.78, reviewer decides flags | 0.8855 | 0.9416 | 0.8220 | 0.0510 | 0.1780 | 0.4985 |
| DeBERTa-v3 0.5, reviewer decides flags | 0.8825 | 0.9332 | 0.8240 | 0.0590 | 0.1760 | 0.5095 |
| DeBERTa-v3 0.12, reviewer decides flags | 0.8830 | 0.9209 | 0.8380 | 0.0720 | 0.1620 | 0.5320 |
| band 0.12-0.98 reviewed, >=0.98 blocked | 0.8830 | 0.9209 | 0.8380 | 0.0720 | 0.1620 | 0.5320 |
| band 0.5-0.98 reviewed, >=0.98 blocked | 0.8825 | 0.9332 | 0.8240 | 0.0590 | 0.1760 | 0.5095 |

## Accuracy by source (DeBERTa-v3 alone vs. with review of flags)

| source | deberta mean | deberta size | chain mean | chain size |
|---|---|---|---|---|
| aegis | 0.8767 | 219 | 0.8447 | 219 |
| beavertails | 0.8986 | 572 | 0.8566 | 572 |
| civil_comments | 0.9277 | 498 | 0.8835 | 498 |
| claude_generated | 1.0000 | 221 | 0.9955 | 221 |
| fineweb_edu | 1.0000 | 166 | 1.0000 | 166 |
| hate_speech | 0.8224 | 107 | 0.8224 | 107 |
| hatexplain | 0.8308 | 65 | 0.8308 | 65 |
| openai_moderation | 1.0000 | 11 | 0.8182 | 11 |
| phishing_email | 0.9500 | 100 | 0.8200 | 100 |
| toxic_chat | 0.8780 | 41 | 0.9024 | 41 |
