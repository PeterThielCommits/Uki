# run_id=20261212-caef611-4652bf

[REAL DATA] WhatsApp class chat, 10353 messages, 51 authors; counts only.

- langid primary: {'kk': 7114, 'ru': 2597, 'other': 642}; script: {'cyrl': 9662, 'latn': 645, 'translit': 46}
- messages with Kazakh letters: 0.655
- Kazakh і typed without Kazakh letters: ы 73, и 8 (share ы 0.901)
- PII spans: {'phone': 52, 'address': 14, 'card': 3, 'password': 14, 'api_key': 14} (secret-class 31)

- sample frozen_seed1.tsv: n=60 labels={'k': 52, 'r': 2, 'o': 6}, Kazakh detected as kk 0.0 [0.000; 0.069], Russian kept 2/2, detected by label {'k': {'ru': 52}, 'r': {'ru': 2}, 'o': {'ru': 6}}
- sample frozen_seed2.tsv: n=100 labels={'k': 82, 'r': 8, 'o': 10}, Kazakh detected as kk 0.0 [0.000; 0.045], Russian kept 8/8, detected by label {'k': {'ru': 82}, 'r': {'ru': 8}, 'o': {'ru': 10}}