# run_id=20261212-c67157b-de71e6

| file | rows | chars | sha256 |
|---|---:|---:|---|
| eval_abai.jsonl | 51 | 36348 | `388f7ae1958761e5` |
| train_abai.jsonl | 119 | 92643 | `4f26b06a510b6478` |
| eval_wiki_kk.jsonl | 150 | 66145 | `16873b56e4a0f68b` |
| eval_web_kk.jsonl | 150 | 80052 | `31c716018e6a815d` |
| eval_web_ru.jsonl | 150 | 79829 | `955f642ec06315ed` |
| train_kk.jsonl | 573 | 1500060 | `2c7884115abff296` |
| train_ru.jsonl | 128 | 300855 | `60be37b1dccf1ec4` |

Rejected (count by reason):

- fineweb_filter: 4530
- kk:digits: 1
- kk:eval_overlap: 50
- kk:long_word: 3
- kk:not_cyrillic: 29
- kk:not_kazakh: 4
- kk:pii: 49
- kk:repeated_lines: 1
- kk:too_short: 1
- ru:eval_overlap: 1
- ru:not_cyrillic: 55
- ru:pii: 13
- ru:repetitive: 1
- ru:too_short: 10
