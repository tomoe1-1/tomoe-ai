# 任务会玩进度 (task readiness)

- source: `models/current.json` (2026-10-25T22:42:34)
- generated: 2026-11-10T11:18:26
- counts: READY=0, PARTIAL=0, NEEDS_WORK=0, THIN=18, NO_DATA=0

Bar: READY = precision>=0.99 & coverage>=0.5 & n>=30 & episodes>=5; PARTIAL = precision>=0.95 & coverage>=0.3.

## THIN (18)

| task | n | top-1 | precision | coverage | gap to READY |
|---|---:|---:|---:|---:|---|
| AbyssShadows | 8 | 1.000 | 1.000 | 0.750 | need 22 more test pairs (have 8; run the task more) |
| AreaBoss | 50 | 0.960 | 1.000 | 0.800 | - |
| Chess | 259 | 0.517 | 0.724 | 0.629 | precision 0.724 -> 0.99 (+0.266) |
| Delegation | 15 | 0.600 | 1.000 | 0.400 | need 15 more test pairs (have 15; run the task more); coverage 0.400 -> 0.5 (+0.100) |
| DemonEncounter | 41 | 0.805 | 1.000 | 0.634 | - |
| DraftDuel | 23 | 0.609 | 0.778 | 0.391 | need 7 more test pairs (have 23; run the task more); precision 0.778 -> 0.99 (+0.212); coverage 0.391 -> 0.5 (+0.109) |
| GoldYoukai | 15 | 0.933 | 1.000 | 0.733 | need 15 more test pairs (have 15; run the task more) |
| Hunt | 13 | 0.923 | 1.000 | 0.462 | need 17 more test pairs (have 13; run the task more); coverage 0.462 -> 0.5 (+0.038) |
| KekkaiActivation | 33 | 0.909 | 1.000 | 0.636 | - |
| KekkaiUtilize | 36 | 0.861 | 1.000 | 0.722 | - |
| Nian | 19 | 0.895 | 0.933 | 0.789 | need 11 more test pairs (have 19; run the task more); precision 0.933 -> 0.99 (+0.057) |
| Pets | 14 | 0.786 | 1.000 | 0.571 | need 16 more test pairs (have 14; run the task more) |
| RealmRaid | 221 | 0.783 | 0.922 | 0.815 | precision 0.922 -> 0.99 (+0.068) |
| RyouToppa | 417 | 0.954 | 0.963 | 0.983 | precision 0.963 -> 0.99 (+0.027) |
| Sougenbi | 11 | 0.727 | 0.857 | 0.636 | need 19 more test pairs (have 11; run the task more); precision 0.857 -> 0.99 (+0.133) |
| SoulsTidy | 14 | 0.786 | 0.857 | 0.500 | need 16 more test pairs (have 14; run the task more); precision 0.857 -> 0.99 (+0.133) |
| TalismanPass | 14 | 0.857 | 0.857 | 1.000 | need 16 more test pairs (have 14; run the task more); precision 0.857 -> 0.99 (+0.133) |
| WantedQuests | 76 | 0.816 | 0.907 | 0.711 | precision 0.907 -> 0.99 (+0.083) |
