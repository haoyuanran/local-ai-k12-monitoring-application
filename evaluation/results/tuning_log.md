# Tuning without retraining (chosen on validation, reported on test)


## domain: best accuracy point per model/ensemble

| model | threshold | accuracy | precision | recall | test_auc | ece_before | ece_after |
|---|---|---|---|---|---|---|---|
| DeBERTa-v3 + DeBERTa-v3-large + Logistic Regression + ModernBERT | 0.4600 | 0.8735 | 0.9190 | 0.8191 | 0.9334 | 0.0477 | 0.0393 |
| DeBERTa-v3 + DeBERTa-v3-large + ModernBERT | 0.4500 | 0.8727 | 0.9129 | 0.8240 | 0.9366 | 0.0367 | 0.0369 |
| DeBERTa-v3-large + ModernBERT | 0.4600 | 0.8720 | 0.9192 | 0.8157 | 0.9349 | 0.0405 | 0.0386 |
| DeBERTa-v3-large + Logistic Regression + ModernBERT | 0.4700 | 0.8706 | 0.9290 | 0.8026 | 0.9301 | 0.0592 | 0.0462 |
| DeBERTa-v3-large + Logistic Regression | 0.4500 | 0.8704 | 0.9232 | 0.8080 | 0.9243 | 0.0617 | 0.0532 |
| DeBERTa-v3 + DeBERTa-v3-large + Logistic Regression | 0.5100 | 0.8682 | 0.9263 | 0.8002 | 0.9297 | 0.0449 | 0.0411 |
| DeBERTa-v3-large | 0.5900 | 0.8681 | 0.9319 | 0.7942 | 0.9322 | 0.0525 | 0.0520 |
| DeBERTa-v3 + DeBERTa-v3-large | 0.4300 | 0.8657 | 0.8907 | 0.8337 | 0.9343 | 0.0462 | 0.0457 |
| DeBERTa-v3 + ModernBERT | 0.5300 | 0.8646 | 0.9142 | 0.8048 | 0.9323 | 0.0347 | 0.0353 |
| DeBERTa-v3 + Logistic Regression + ModernBERT | 0.5300 | 0.8644 | 0.9328 | 0.7854 | 0.9286 | 0.0497 | 0.0372 |
| Logistic Regression + ModernBERT | 0.5100 | 0.8580 | 0.9251 | 0.7791 | 0.9186 | 0.0672 | 0.0460 |
| DeBERTa-v3 + Logistic Regression | 0.5400 | 0.8575 | 0.9083 | 0.7954 | 0.9183 | 0.0429 | 0.0391 |
| DeBERTa-v3 | 0.8400 | 0.8568 | 0.9261 | 0.7754 | 0.9233 | 0.0596 | 0.0599 |
| ModernBERT | 0.5900 | 0.8567 | 0.9239 | 0.7774 | 0.9239 | 0.0332 | 0.0407 |
| Logistic Regression | 0.4300 | 0.7851 | 0.8513 | 0.6908 | 0.8599 | 0.0301 | 0.0540 |

## text: best accuracy point per model/ensemble

| model | threshold | accuracy | precision | recall | test_auc | ece_before | ece_after |
|---|---|---|---|---|---|---|---|
| DeBERTa-v3-large + ModernBERT | 0.4800 | 0.9174 | 0.9104 | 0.9258 | 0.9726 | 0.0500 | 0.0124 |
| DeBERTa-v3 + DeBERTa-v3-large + ModernBERT | 0.4400 | 0.9156 | 0.9016 | 0.9331 | 0.9735 | 0.0385 | 0.0112 |
| DeBERTa-v3-large | 0.6200 | 0.9148 | 0.9285 | 0.8989 | 0.9725 | 0.0427 | 0.0346 |
| DeBERTa-v3 + DeBERTa-v3-large + Logistic Regression | 0.4500 | 0.9137 | 0.9022 | 0.9280 | 0.9645 | 0.0591 | 0.0108 |
| DeBERTa-v3 + DeBERTa-v3-large | 0.4400 | 0.9134 | 0.9008 | 0.9291 | 0.9737 | 0.0392 | 0.0240 |
| DeBERTa-v3 + DeBERTa-v3-large + Logistic Regression + ModernBERT | 0.4200 | 0.9108 | 0.8892 | 0.9385 | 0.9679 | 0.0617 | 0.0094 |
| DeBERTa-v3-large + Logistic Regression + ModernBERT | 0.5200 | 0.9095 | 0.9099 | 0.9089 | 0.9644 | 0.0752 | 0.0109 |
| DeBERTa-v3 + ModernBERT | 0.4500 | 0.9092 | 0.8914 | 0.9318 | 0.9688 | 0.0412 | 0.0191 |
| DeBERTa-v3 | 0.7800 | 0.9088 | 0.9119 | 0.9049 | 0.9678 | 0.0291 | 0.0278 |
| DeBERTa-v3 + Logistic Regression + ModernBERT | 0.4800 | 0.9062 | 0.8906 | 0.9260 | 0.9611 | 0.0605 | 0.0144 |
| DeBERTa-v3 + Logistic Regression | 0.5300 | 0.8985 | 0.9007 | 0.8958 | 0.9517 | 0.0517 | 0.0224 |
| ModernBERT | 0.5800 | 0.8960 | 0.8880 | 0.9063 | 0.9600 | 0.0443 | 0.0278 |
| DeBERTa-v3-large + Logistic Regression | 0.5100 | 0.8955 | 0.9040 | 0.8849 | 0.9565 | 0.0710 | 0.0235 |
| Logistic Regression + ModernBERT | 0.5200 | 0.8812 | 0.8788 | 0.8843 | 0.9457 | 0.0610 | 0.0230 |
| Logistic Regression | 0.4400 | 0.8074 | 0.7960 | 0.8266 | 0.8770 | 0.0462 | 0.0538 |
