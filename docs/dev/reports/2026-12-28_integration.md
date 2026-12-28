# Integration of the branches of 2026-12-26 / 27

Branch `integ-2026-12-27`, from `wave3h-ism2g4` `47ca517`. NumPy engine only; nothing here ran on the device. Resume: the last row of "Merges" is the last branch done.
The reviewer added `burst-gnss-more` (after `burst-gps-l1`) to the order while this ran.

## Expected conflicts (dry runs against `47ca517`, before the first merge)

| branch | head | files that conflict |
|---|---|---|
| `wave3j-uas` | `5976b8b` | ANNOTATIONS, follow, emitters, bluetooth_le.yaml, verifier of lora_us915, three pinned CSV, test_lut_synthetic, test_narrowband_rows, test_negative_sets, test_stage_rows, audit_false_positives |
| `burst-vor-ils` | `bb737e2` | ANNOTATIONS, PLAN, emitters, test_negative_sets |
| `burst-radiosonde` | `dd0c2b7` | follow, emitters, test_narrowband_rows, test_negative_sets, test_stage_rows, test_tighten |
| `burst-meteor-lrpt` | `69286f1` | ANNOTATIONS, test_negative_sets |
| `burst-iridium` | `7755481` | emitters, test_stage_rows |
| `burst-dsc-vhf` | `67ccf06` | emitters, test_narrowband_rows, test_stage_rows |
| `burst-cv2x` | `2466ea9` | follow, emitters, test_negative_sets, test_stage_rows |
| `burst-r900` | `651d01c` | PLAN, emitters, test_grouped_ladder, test_narrowband_rows, test_stage_rows, audit_false_positives |
| `burst-zwave-lr` | `787e795` | PLAN, UNVERIFIED, test_grouped_ladder, test_narrowband_rows, test_negative_sets, test_stage_rows, test_tighten, audit_false_positives |
| `burst-trunking` | `5754081` | ANNOTATIONS, emitters, test_negative_sets |
| `burst-ax25-9600` | `23b5235` | follow, test_narrowband_rows, test_stage_rows |
| `burst-ctcss-dcs` | `fc51ce6` | none |
| `burst-wireless-mic` | `33a90c7` | ANNOTATIONS, emitters, test_stage_rows |
| `burst-sdars` | `6fc12bd` | UNVERIFIED, emitters, test_stage_rows |
| `burst-halow` | `8538640` | test_negative_sets, test_stage_rows, audit_false_positives |
| `burst-dsrc` | `6e914aa` | ANNOTATIONS |
| `burst-lte-laa` | `d9f171d` | test_negative_sets |
| `burst-gps-l1` | `7bb6a91` | ANNOTATIONS, PLAN, emitters, test_negative_sets, test_tighten, audit_false_positives |
| `burst-gnss-more` | `606df8c` | as `burst-gps-l1` |
| `burst-ism433` | `2ab609a` | test_negative_sets |

The burst branches also conflict with one another in the same list files, whatever the order. No order is clearly better: the order given is kept.

Resolution used throughout: where both sides add to a list or table, both are kept, ours first. A line both sides edited is merged token by token against the common ancestor.
Commit trailer: `Claude Code` (this session's own attribution rule), not the line named in the brief.

## Merges

