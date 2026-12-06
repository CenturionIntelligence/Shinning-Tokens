| Measurement                                     | Result                                |
| ----------------------------------------------- | ------------------------------------- |
| Version / model parameters                      | V4.10.1 / 197,393,536                 |
| Tokenizer / native vocabulary IDs               | Qwen/Qwen2.5-0.5B / 151,665           |
| Tied embedding/head rows × width                | 151,668 × 640                         |
| Parameter change from V4                        | -70707200                             |
| Final batches: short / long                     | 3 × 1,024 / 2 × 2,048                 |
| Discovery trigger / actual start update         | 1,000, or memory failure / 1000       |
| Discovery updates / maximum                     | 64 / 256                              |
| Short / long scored tokens                      | {'long': 18414419, 'short': 57122993} |
| Compilation seconds inside training             | 107.918                               |
| Training / learning / performance               | PASS / PASS / FAIL                    |
| Profiling requirements / telemetry              | FAIL / PARTIAL                        |
| Actual training seconds                         | 1,200.014                             |
| Updates / useful tokens                         | 23,110 / 75,537,412                   |
| Useful tokens/s                                 | 62,947.1                              |
| Scored input bytes/s                            | 250,380.6                             |
| Useful occupancy                                | 99.98%                                |
| Initial → final FineWiki macro BPB              | 5.793479 → 1.810368                   |
| Initial → final in-mixture pooled BPB           | 4.296829 → 1.455923                   |
| Compilation / initial eval / final eval seconds | 107.74 / 2.71 / 2.59                  |
| Weights save and file-check seconds             | 14.094                                |
| Checkpoint restoration check                    | Disabled as requested                 |
| Whole notebook through report seconds           | 2,336.167                             |
| Estimated training / total CU at 2.92/hour      | 0.97334 / 1.89489                     |

| Measurement                                                | Result                                 |
| ---------------------------------------------------------- | -------------------------------------- |
| Reported device capacity GiB                               | 15.748                                 |
| Sampled maximum active GiB / % capacity                    | 5.407 / 34.333%                        |
| Training allocator peak % / scope                          | 34.333% / isolated_new_high_water_mark |
| Compiler + inactive context/evaluation estimate % capacity | 68.863% (estimate)                     |
| Memory sampling overhead ms                                | 5.775                                  |

```
Memory limits: Synchronized samples can miss temporary peaks. Lifetime counters include earlier phases unless a new peak was reached during training. Allocator counters may not expose every runtime-owned buffer. Reserved pool bytes are not active tensor bytes; compiler estimates are separate.

```

| Measurement                  | Result                                                                                                                                                                   |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| device_idle_time             | 1.200%                                                                                                                                                                   |
| host_idle_time               | UNAVAILABLE: XProf host-op idle accounting does not establish Python/CPU idle or blocked dispatch time. See separately measured host wait and dispatch gaps.             |
| matrix_unit_utilization      | UNAVAILABLE: No supported TPU utilization-counter message was exported. Default zeros are not measurements; inspect raw-counter audit. Runtime cause is not established. |
| memory_bandwidth_utilization | UNAVAILABLE: No supported TPU utilization-counter message was exported. Default zeros are not measurements; inspect raw-counter audit. Runtime cause is not established. |

| Operation category    | ms/update | Accounted operation time % |
| --------------------- | --------- | -------------------------- |
| attention             | 13.433    | 25.588                     |
| cross_entropy         | 1.572     | 2.995                      |
| mlp                   | 9.437     | 17.976                     |
| optimizer_updates     | 6.829     | 13.008                     |
| other_or_fused        | 8.115     | 15.458                     |
| vocabulary_projection | 13.111    | 24.974                     |

```
Operation timing scope: Summed HLO self-time over profiled device cores; includes forward/backward; excludes idle. Not elapsed wall time.
Host enqueue/wait/gaps: {
  "between_dispatch_wall_ms": 3.6455799991017557,
  "enqueue_wall_ms": 13.415379999969446,
  "note": "Host wall-clock durations around enqueue and synchronous completion APIs, including API overhead. These are not OS CPU-idle percentages; synchronization can overlap TPU execution.",
  "synchronization_call_percent_of_window": 98.95611583312922,
  "synchronization_call_wall_ms": 1687.5083410013758
}

```

| Measurement                                   | Result          |
| --------------------------------------------- | --------------- |
| ESTIMATED compute TFLOP/s / % peak            | 105.00 / 51.80% |
| ESTIMATED HBM GiB/s / % peak                  | 452.51 / 59.31% |
| Diagnostic updates / total diagnostic seconds | 32 / 38.78      |

```
Compiler FLOP/byte costs divided by observed duration. Not hardware-counter measurements or MXU busy time. Estimates may exceed physical peak; never clamp them.

```

| FineWiki language | Initial BPB | Final BPB | Change    |
| ----------------- | ----------- | --------- | --------- |
| arb_Arab          | 4.783636    | 1.466166  | -3.317470 |
| cmn_Hani          | 5.295294    | 2.153710  | -3.141584 |
| deu_Latn          | 7.475161    | 1.761286  | -5.713874 |
| eng_Latn          | 4.194159    | 1.508309  | -2.685849 |
| fra_Latn          | 5.892864    | 1.899907  | -3.992958 |
| hin_Deva          | 6.272002    | 1.040588  | -5.231415 |
| ibo_Latn          | 6.226733    | 2.205810  | -4.020923 |
| jpn_Jpan          | 5.060021    | 1.621501  | -3.438520 |
| por_Latn          | 5.201538    | 1.853016  | -3.348522 |
| rus_Cyrl          | 4.287136    | 1.700637  | -2.586499 |
| sot_Latn          | 6.199648    | 2.003839  | -4.195809 |
| spa_Latn          | 5.090927    | 1.770785  | -3.320142 |
| swh_Latn          | 6.651114    | 1.807260  | -4.843854 |
| tsn_Latn          | 6.378945    | 1.867374  | -4.511572 |
| xho_Latn          | 6.879645    | 2.225977  | -4.653669 |
| zul_Latn          | 6.806839    | 2.079724  | -4.727115 |

```
Historical comparison: {
  "bpb_difference_from_reference": null,
  "controlled_same_budget_comparison": false,
  "current_batch": 3,
  "current_budget_seconds": 1200.0,
  "current_corpus": "expanded 256 MiB",
  "current_sequence_length": 1024,
  "current_training_contexts": [
    1024,
    2048
  ],
  "note": "Descriptive historical comparison only. Corpus, language coverage, batch schedule, training context and duration differ. BPB and throughput do not isolate implementation efficiency.",
  "reference_batch": 2,
  "reference_finewiki_macro_bpb": 2.9347027242183685,
  "reference_sequence_length": 1024,
  "reference_tokens_per_second": 45734.29605429257,
  "reference_training_seconds": 60.014611282999795,
  "reference_version": "V3.5",
  "same_evaluation_context_length": true,
  "same_tokenizer_and_corpus": false,
  "throughput_ratio_to_reference": null
}
Required measurements: {
  "host_and_device_idle_time": "FAIL",
  "matrix_unit_utilization": "FAIL",
  "memory_bandwidth_utilization": "FAIL",
  "operation_timings": "PASS",
  "training_memory": "PASS"
}
Training requirements: {
  "V4.10.1-021_DOWNLOAD_BOUND": "PASS",
  "V4.10.1-022_PREFIX_CACHE": "PASS",
  "V4.10.1-023_MERGE_ORDER": "PASS",
  "V4.10.1-024_SOURCE_COMPLETE": "PASS",
  "V4.10.1-qwen25-001_ONE_ATTEMPT": "PASS",
  "V4.10.1-qwen25-002_ONE_V5E": "PASS",
  "V4.10.1-qwen25-003_SOURCE_PINS": "PASS",
  "V4.10.1-qwen25-004_FROZEN_CORPUS": "PASS",
  "V4.10.1-qwen25-005_SPLIT_SEPARATION": "PASS",
  "V4.10.1-qwen25-006_INPUT_BYTE_ATTRIBUTION": "PASS",
  "V4.10.1-qwen25-007_INTACT_PACKING": "PASS",
  "V4.10.1-qwen25-008_NATIVE_ATTENTION_MASK": "PASS",
  "V4.10.1-qwen25-009_RESIDENT_INPUTS": "PASS",
  "V4.10.1-qwen25-010_GEMMA_BACKBONE": "PASS",
  "V4.10.1-qwen25-011_OPTIMIZER_ROUTING": "PASS",
  "V4.10.1-qwen25-012_TIMED_DISPATCH": "PASS",
  "V4.10.1-qwen25-013_DISPATCH_BOUND": "PASS",
  "V4.10.1-qwen25-014_FINITE_UPDATES": "PASS",
  "V4.10.1-qwen25-015_ZERO_EXTRA_UPDATES": "PASS",
  "V4.10.1-qwen25-016_FIXED_EVALUATION": "PASS",
  "V4.10.1-qwen25-017_WEIGHTS_ARTIFACT": "PASS",
  "V4.10.1-qwen25-018_CHANGED_WEIGHTS": "PASS",
  "V4.10.1-qwen25-019_MINIMUM_UPDATES": "PASS",
  "V4.10.1-qwen25-020_BYTE_ACCOUNTING": "PASS",
  "V4.10.1-qwen25-025_NATIVE_TRAINING": "PASS",
  "V4.10.1-qwen25-026_COMBINED_EVALUATOR": "PASS",
  "V4.10.1-qwen25-027_CPU_ACCOUNTING": "PASS",
  "V4.10.1-qwen25-028_WEIGHTS_ONLY": "PASS",
  "V4.10.1-qwen25-029_NO_RESTORE_CHECK": "PASS",
  "V4.10.1-qwen25-030_INITIAL_BATCHES": "PASS",
  "V4.10.1-qwen25-031_TOKEN_SCHEDULE": "PASS",
  "V4.10.1-qwen25-032_CONTEXT_CURSORS": "PASS",
  "V4.10.1-qwen25-033_DELAYED_BOUNDED_DISCOVERY": "PASS",
  "V4.10.1-qwen25-034_LOCKED_BATCHES": "PASS",
  "V4.10.1-qwen25-035_COMPILE_TRIGGER": "PASS"
}
Performance targets: {
  "notebook_seconds_at_most_1800": false,
  "occupancy_at_least_95_percent": true,
  "pretraining_compilation_seconds_at_most_180": true,
  "throughput_at_least_v35_reference": true
}
Timed source byte shares: {
  "code_cpp": 0.020299918436457787,
  "code_html": 0.004852399396815995,
  "code_java": 0.020666589269843515,
  "code_javascript": 0.014767951546011971,
  "code_python": 0.030171910742980146,
  "code_rust": 0.009865169439966666,
  "dclm": 0.14819497470783338,
  "math": 0.05039184854226727,
  "multilingual_web": 0.3000530432943633,
  "pdf_edu": 0.25044143114558437,
  "translations": 0.049982506502973964,
  "web_edu": 0.10031225697490166,
  "wiki_holdout": 0.0
}
Timed language byte shares: {
  "arb_Arab": 0.04267573895355772,
  "cmn_Hani": 0.03474960821935358,
  "deu_Latn": 0.016811193729331667,
  "eng_Latn": 0.672621552546147,
  "fra_Latn": 0.031780303350771005,
  "hin_Deva": 0.043622123796473795,
  "ibo_Latn": 0.009868537606285867,
  "jpn_Jpan": 0.024876251339520077,
  "por_Latn": 0.014784885567980443,
  "rus_Cyrl": 0.02484382108990121,
  "sot_Latn": 0.007916285836998417,
  "spa_Latn": 0.020148098006797052,
  "swh_Latn": 0.02513379291851818,
  "tsn_Latn": 0.010129647045258457,
  "xho_Latn": 0.010100458489310443,
  "zul_Latn": 0.009937701503795068
}
Artifacts: /content/drive/MyDrive/ShiningGem/colab-v5e1/V4.10.1__qwen25/20261030T082237Z-0a3b64b1
Batch decisions: [
  {
    "action": "increase",
    "additional_observed_resident_bytes": 570990744,
    "allocator_snapshot": {
      "active_percent": 31.073646204161218,
      "bytes_in_use": 5254347264,
      "bytes_limit": 16909336064,
      "bytes_reserved": 4841849856,
      "peak_bytes_in_use": 5254352896,
      "peak_bytes_reserved": 4841849856,
      "reserved_percent": 28.634180772527817,
      "training_elapsed_seconds": 44.43347678800001
    },
    "at_update": 1016,
    "batch": 3,
    "candidate_compiler_peak_plus_other_resident_bytes": 11651206656,
    "decision_complete_seconds": 83.52416453899968,
    "device_capacity_bytes": 16909336064,
    "discovery_updates": 16,
    "dispatch_seconds": 0.6930202359999384,
    "elapsed_seconds": 44.43347678800001,
    "mode": "short",
    "next_candidate_batch": 4,
    "previous_selected_tokens_per_second": null,
    "projected_next_peak_bytes": 11946268910,
    "reason": "Measure the next admitted batch using real training updates.",
    "selected_batch": 3,
    "tokens_per_second": 70924.33589486753,
    "window_tokens": 49152,
    "window_updates": 16
  },
  {
    "action": "increase",
    "additional_observed_resident_bytes": 571095192,
    "allocator_snapshot": {
      "active_percent": 31.073646204161218,
      "bytes_in_use": 5254347264,
      "bytes_limit": 16909336064,
      "bytes_reserved": 4841849856,
      "peak_bytes_in_use": 5254353408,
      "peak_bytes_reserved": 4841849856,
      "reserved_percent": 28.634180772527817,
      "training_elapsed_seconds": 84.50488089600003
    },
    "at_update": 1032,
    "batch": 1,
    "candidate_compiler_peak_plus_other_resident_bytes": 12215348224,
    "decision_complete_seconds": 122.16355147900003,
    "device_capacity_bytes": 16909336064,
    "discovery_updates": 32,
    "dispatch_seconds": 0.9711359180000727,
    "elapsed_seconds": 84.50488089600003,
    "mode": "long",
    "next_candidate_batch": 2,
    "previous_selected_tokens_per_second": null,
    "projected_next_peak_bytes": 17022118553,
    "reason": "Measure the next admitted batch using real training updates.",
    "selected_batch": 1,
    "tokens_per_second": 33741.929829432534,
    "window_tokens": 32768,
    "window_updates": 16
  },
  {
    "action": "lock",
    "at_update": 1048,
    "batch": 4,
    "decision_complete_seconds": 123.11433200800002,
    "discovery_updates": 48,
    "dispatch_seconds": 0.9403636500001085,
    "elapsed_seconds": 123.1127040880001,
    "mode": "short",
    "previous_selected_tokens_per_second": 70924.33589486753,
    "reason": "Larger batch did not improve useful dispatch tokens/s by at least 2%.",
    "selected_batch": 3,
    "tokens_per_second": 69690.06086102163,
    "window_tokens": 65534,
    "window_updates": 16
  },
  {
    "action": "lock",
    "additional_observed_resident_bytes": 1122147992,
    "allocator_snapshot": {
      "active_percent": 34.3325133643757,
      "bytes_in_use": 5805400064,
      "bytes_limit": 16909336064,
      "bytes_reserved": 6839256064,
      "peak_bytes_in_use": 5805405696,
      "peak_bytes_reserved": 6839256064,
      "reserved_percent": 40.44662686999749,
      "training_elapsed_seconds": 124.1466094919997
    },
    "at_update": 1064,
    "batch": 2,
    "candidate_compiler_peak_plus_other_resident_bytes": 16026989056,
    "decision_complete_seconds": 155.38824527499992,
    "device_capacity_bytes": 16909336064,
    "discovery_updates": 64,
    "dispatch_seconds": 1.0216590539998833,
    "elapsed_seconds": 124.1466094919997,
    "mode": "long",
    "previous_selected_tokens_per_second": 33741.929829432534,
    "projected_next_peak_bytes": 16594948736,
    "reason": "Candidate executable exceeds the memory budget or has no estimate; never executed.",
    "selected_batch": 2,
    "tokens_per_second": 64146.644365770466,
    "window_tokens": 65536,
    "window_updates": 16
  }
]
Context transitions: [
  {
    "batch": 3,
    "cycle": 0,
    "elapsed_seconds": 2.1999994714860804e-07,
    "long_batch": 1,
    "mode": "short",
    "phase": "initial_batches",
    "short_batch": 3,
    "tokens": 0,
    "update": 0
  },
  {
    "batch": 1,
    "cycle": 0,
    "elapsed_seconds": 42.40328804599994,
    "long_batch": 1,
    "mode": "long",
    "phase": "initial_batches",
    "short_batch": 3,
    "tokens": 3000499,
    "update": 977
  },
  {
    "batch": 3,
    "cycle": 0,
    "elapsed_seconds": 43.7300687930001,
    "long_batch": 1,
    "mode": "short",
    "phase": "discovery",
    "short_batch": 3,
    "tokens": 3047603,
    "update": 1000
  },
  {
    "batch": 1,
    "cycle": 0,
    "elapsed_seconds": 83.53372404799984,
    "long_batch": 1,
    "mode": "long",
    "phase": "discovery",
    "short_batch": 3,
    "tokens": 3096755,
    "update": 1016
  },
  {
    "batch": 4,
    "cycle": 0,
    "elapsed_seconds": 122.17232232800006,
    "long_batch": 1,
    "mode": "short",
    "phase": "discovery",
    "short_batch": 3,
    "tokens": 3129523,
    "update": 1032
  },
  {
    "batch": 2,
    "cycle": 0,
    "elapsed_seconds": 123.12493269800007,
    "long_batch": 1,
    "mode": "long",
    "phase": "discovery",
    "short_batch": 3,
    "tokens": 3195057,
    "update": 1048
  },
  {
    "batch": 2,
    "cycle": 0,
    "elapsed_seconds": 155.4064404339997,
    "long_batch": 2,
    "mode": "long",
    "phase": "locked_training",
    "short_batch": 3,
    "tokens": 3260593,
    "update": 1064
  },
  {
    "batch": 3,
    "cycle": 1,
    "elapsed_seconds": 166.80568863500002,
    "long_batch": 2,
    "mode": "short",
    "phase": "locked_training",
    "short_batch": 3,
    "tokens": 4001928,
    "update": 1245
  },
  {
    "batch": 2,
    "cycle": 1,
    "elapsed_seconds": 209.29243110900006,
    "long_batch": 2,
    "mode": "long",
    "phase": "locked_training",
    "short_batch": 3,
    "tokens": 7002665,
    "update": 2222
  },
  {
    "batch": 3,
    "cycle": 2,
    "elapsed_seconds": 224.5293837449999,
    "long_batch": 2,
    "mode": "short",
    "phase": "locked_training",
    "short_batch": 3,
    "tokens": 8001856,
    "update": 2466
  },
  {
    "batch": 2,
    "cycle": 2,
    "elapsed_seconds": 267.07846614499977,
    "long_batch": 2,
    "mode": "long",
    "phase": "locked_training",
    "short_batch": 3,
    "tokens": 11002393,
    "update": 3443
  },
  {
    "batch": 3,
    "cycle": 3,
    "elapsed_seconds": 282.3217899609999,
    "long_batch": 2,
    "mode": "short",
    "phase": "locked_training",
    "short_batch": 3,
    "tokens": 12001698,
    "update": 3687
  },
  {
    "batch": 2,
    "cycle": 3,
    "elapsed_seconds": 324.87823452099974,
    "long_batch": 2,
    "mode": "long",
    "phase": "locked_training",
    "short_batch": 3,
    "tokens": 15002315,
    "update": 4664
  },
  {
    "batch": 3,
    "cycle": 4,
    "elapsed_seconds": 340.1311218349997,
    "long_batch": 2,
    "mode": "short",
    "phase": "locked_training",
    "short_batch": 3,
    "tokens": 16001566,
    "update": 4908
  },
  {
    "batch": 2,
    "cycle": 4,
    "elapsed_seconds": 382.6971636349999,
    "long_batch": 2,
    "mode": "long",
    "phase": "locked_training",
    "short_batch": 3,
    "tokens": 19002263,
    "update": 5885
  },
  {
    "batch": 3,
    "cycle": 5,
    "elapsed_seconds": 397.9442186000001,
    "long_batch": 2,
    "mode": "short",
    "phase": "locked_training",
    "short_batch": 3,
    "tokens": 20001589,
    "update": 6129
  },
  {
    "batch": 2,
    "cycle": 5,
    "elapsed_seconds": 440.5036705900002,
    "long_batch": 2,
    "mode": "long",
    "phase": "locked_training",
    "short_batch": 3,
    "tokens": 23002035,
    "update": 7106
  },
  {
    "batch": 3,
    "cycle": 6,
    "elapsed_seconds": 455.74820522499977,
    "long_batch": 2,
    "mode": "short",
    "phase": "locked_training",
    "short_batch": 3,
    "tokens": 24001202,
    "update": 7350
  },
  {
    "batch": 2,
    "cycle": 6,
    "elapsed_seconds": 498.30365899499975,
    "long_batch": 2,
    "mode": "long",
    "phase": "locked_training",
    "short_batch": 3,
    "tokens": 27001721,
    "update": 8327
  },
  {
    "batch": 3,
    "cycle": 7,
    "elapsed_seconds": 513.5387846510002,
    "long_batch": 2,
    "mode": "short",
    "phase": "locked_training",
    "short_batch": 3,
    "tokens": 28000890,
    "update": 8571
  },
  {
    "batch": 2,
    "cycle": 7,
    "elapsed_seconds": 556.0449950619995,
    "long_batch": 2,
    "mode": "long",
    "phase": "locked_training",
    "short_batch": 3,
    "tokens": 31001677,
    "update": 9548
  },
  {
    "batch": 3,
    "cycle": 8,
    "elapsed_seconds": 571.286649181,
    "long_batch": 2,
    "mode": "short",
    "phase": "locked_training",
    "short_batch": 3,
    "tokens": 32001023,
    "update": 9792
  },
  {
    "batch": 2,
    "cycle": 8,
    "elapsed_seconds": 613.7815295270002,
    "long_batch": 2,
    "mode": "long",
    "phase": "locked_training",
    "short_batch": 3,
    "tokens": 35001706,
    "update": 10769
  },
  {
    "batch": 3,
    "cycle": 9,
    "elapsed_seconds": 629.0130682970002,
    "long_batch": 2,
    "mode": "short",
    "phase": "locked_training",
    "short_batch": 3,
    "tokens": 36000922,
    "update": 11013
  },
  {
    "batch": 2,
    "cycle": 9,
    "elapsed_seconds": 671.5268934309997,
    "long_batch": 2,
    "mode": "long",
    "phase": "locked_training",
    "short_batch": 3,
    "tokens": 39001505,
    "update": 11990
  },
  {
    "batch": 3,
    "cycle": 10,
    "elapsed_seconds": 686.7678156009997,
    "long_batch": 2,
    "mode": "short",
    "phase": "locked_training",
    "short_batch": 3,
    "tokens": 40000817,
    "update": 12234
  },
  {
    "batch": 2,
    "cycle": 10,
    "elapsed_seconds": 729.2832268149996,
    "long_batch": 2,
    "mode": "long",
    "phase": "locked_training",
    "short_batch": 3,
    "tokens": 43001613,
    "update": 13211
  },
  {
    "batch": 3,
    "cycle": 11,
    "elapsed_seconds": 744.5230923529998,
    "long_batch": 2,
    "mode": "short",
    "phase": "locked_training",
    "short_batch": 3,
    "tokens": 44000824,
    "update": 13455
  },
  {
    "batch": 2,
    "cycle": 11,
    "elapsed_seconds": 787.0693899150001,
    "long_batch": 2,
    "mode": "long",
    "phase": "locked_training",
    "short_batch": 3,
    "tokens": 47001425,
    "update": 14432
  },
  {
    "batch": 3,
    "cycle": 12,
    "elapsed_seconds": 802.3179231349995,
    "long_batch": 2,
    "mode": "short",
    "phase": "locked_training",
    "short_batch": 3,
    "tokens": 48000840,
    "update": 14676
  },
  {
    "batch": 2,
    "cycle": 12,
    "elapsed_seconds": 844.8633571669998,
    "long_batch": 2,
    "mode": "long",
    "phase": "locked_training",
    "short_batch": 3,
    "tokens": 51001588,
    "update": 15653
  },
  {
    "batch": 3,
    "cycle": 13,
    "elapsed_seconds": 860.111769956,
    "long_batch": 2,
    "mode": "short",
    "phase": "locked_training",
    "short_batch": 3,
    "tokens": 52000712,
    "update": 15897
  },
  {
    "batch": 2,
    "cycle": 13,
    "elapsed_seconds": 902.6742467869999,
    "long_batch": 2,
    "mode": "long",
    "phase": "locked_training",
    "short_batch": 3,
    "tokens": 55001423,
    "update": 16874
  },
  {
    "batch": 3,
    "cycle": 14,
    "elapsed_seconds": 917.9193946750001,
    "long_batch": 2,
    "mode": "short",
    "phase": "locked_training",
    "short_batch": 3,
    "tokens": 56000544,
    "update": 17118
  },
  {
    "batch": 2,
    "cycle": 14,
    "elapsed_seconds": 960.4720210169999,
    "long_batch": 2,
    "mode": "long",
    "phase": "locked_training",
    "short_batch": 3,
    "tokens": 59000770,
    "update": 18095
  },
  {
    "batch": 3,
    "cycle": 15,
    "elapsed_seconds": 975.778796603,
    "long_batch": 2,
    "mode": "short",
    "phase": "locked_training",
    "short_batch": 3,
    "tokens": 60004094,
    "update": 18340
  },
  {
    "batch": 2,
    "cycle": 15,
    "elapsed_seconds": 1018.301617176,
    "long_batch": 2,
    "mode": "long",
    "phase": "locked_training",
    "short_batch": 3,
    "tokens": 63001093,
    "update": 19316
  },
  {
    "batch": 3,
    "cycle": 16,
    "elapsed_seconds": 1033.5564352149995,
    "long_batch": 2,
    "mode": "short",
    "phase": "locked_training",
    "short_batch": 3,
    "tokens": 64000442,
    "update": 19560
  },
  {
    "batch": 2,
    "cycle": 16,
    "elapsed_seconds": 1076.1076330959995,
    "long_batch": 2,
    "mode": "long",
    "phase": "locked_training",
    "short_batch": 3,
    "tokens": 67001053,
    "update": 20537
  },
  {
    "batch": 3,
    "cycle": 17,
    "elapsed_seconds": 1091.357131525,
    "long_batch": 2,
    "mode": "short",
    "phase": "locked_training",
    "short_batch": 3,
    "tokens": 68000187,
    "update": 20781
  },
  {
    "batch": 2,
    "cycle": 17,
    "elapsed_seconds": 1133.9131054669997,
    "long_batch": 2,
    "mode": "long",
    "phase": "locked_training",
    "short_batch": 3,
    "tokens": 71000867,
    "update": 21758
  },
  {
    "batch": 3,
    "cycle": 18,
    "elapsed_seconds": 1149.1636149750002,
    "long_batch": 2,
    "mode": "short",
    "phase": "locked_training",
    "short_batch": 3,
    "tokens": 72000141,
    "update": 22002
  },
  {
    "batch": 2,
    "cycle": 18,
    "elapsed_seconds": 1191.7135297369996,
    "long_batch": 2,
    "mode": "long",
    "phase": "locked_training",
    "short_batch": 3,
    "tokens": 75000971,
    "update": 22979
  }
]
Mixed diagnostic: 16 updates at 3x1024, then 16 at 2x2048. Category ms/update average these shapes; not per-context timings.
Delayed batch discovery policy: {
  "context_schedule": "3M short / 1M long cumulative tokens; discovery temporarily measures both contexts.",
  "discovery": {
    "both_locked": true,
    "contexts": {
      "long": {
        "current_batch": 2,
        "lock_reason": "Candidate executable exceeds the memory budget or has no estimate; never executed.",
        "locked": true,
        "observations": [
          {
            "accepted": true,
            "batch": 1,
            "dispatch_seconds": 0.9711359180000727,
            "tokens": 32768,
            "tokens_per_second": 33741.929829432534,
            "updates": 16
          },
          {
            "accepted": true,
            "batch": 2,
            "dispatch_seconds": 1.0216590539998833,
            "tokens": 65536,
            "tokens_per_second": 64146.644365770466,
            "updates": 16
          }
        ],
        "selected_batch": 2,
        "selected_tps": 64146.644365770466,
        "window_seconds": 0.0,
        "window_tokens": 0,
        "window_updates": 0
      },
      "short": {
        "current_batch": 4,
        "lock_reason": "Larger batch did not improve useful dispatch tokens/s by at least 2%.",
        "locked": true,
        "observations": [
          {
            "accepted": true,
            "batch": 3,
            "dispatch_seconds": 0.6930202359999384,
            "tokens": 49152,
            "tokens_per_second": 70924.33589486753,
            "updates": 16
          },
          {
            "accepted": false,
            "batch": 4,
            "dispatch_seconds": 0.9403636500001085,
            "tokens": 65534,
            "tokens_per_second": 69690.06086102163,
            "updates": 16
          }
        ],
        "selected_batch": 3,
        "selected_tps": 70924.33589486753,
        "window_seconds": 0.0,
        "window_tokens": 0,
        "window_updates": 0
      }
    },
    "discovery_updates": 64,
    "finished_at_update": 1064,
    "maximum_discovery_updates": 256,
    "scope": "Largest measured reasonable batch within a bounded real-training search; not a proof of the physical OOM limit.",
    "selected_batches": {
      "long": 2,
      "short": 3
    },
    "window_updates": 16
  },
  "discovery_enabled": true,
  "discovery_start_after_updates": 1000,
  "discovery_started": true,
  "early_memory_trigger": false,
  "initial_batches": {
    "long": 1,
    "short": 3
  },
  "memory_events": [],
  "mode": "delayed_discovery",
  "selected_batches": {
    "long": 2,
    "short": 3
  },
  "started_at_update": 1000
}
Encoding preparation: {
  "cache_reused": false,
  "encode_passes_this_run": 1,
  "encoding_manifest": {
    "bpb_available": true,
    "bpb_unavailable_reason": null,
    "byte_accounting": "Exact scored-input byte ownership from native offsets; overlapping offsets own bytes once. Non-reconstructible text disables BPB.",
    "cache_key": "a6008aa606382af8a43af6d0",
    "domains": [
      "pdf_edu",
      "dclm",
      "web_edu",
      "multilingual_web",
      "math",
      "code_python",
      "code_java",
      "code_cpp",
      "code_javascript",
      "code_rust",
      "code_html",
      "translations",
      "wiki_holdout"
    ],
    "encoding_seconds": 217.35791263300007,
    "files": {
      "in_mix/byte_weights.bin": "85b3785f2607718b5aa44916784a47d748a2d81522cc023ccd92464bd0b9aec6",
      "in_mix/documents.jsonl": "a2d16c07a0df57a72fea6a60ccdb27a7b32c3b195cc5bcc5456be1e7a32c5b5a",
      "in_mix/ids.bin": "c8fa98a66e1de2df1cf5bca35f4647fad2f6c7b35f7b1994bb88d44dd2f74a04",
      "train/byte_weights.bin": "bad9539773bb10a7704893dd80f0dbd420af94d8908fd1c86209c87e79cb8d48",
      "train/documents.jsonl": "c62c0bc001b8e3698937674ccc67487400c86824a557ef5fd94621c96e321368",
      "train/ids.bin": "481f96f45b532a4449003c7d59c8c6b2177e5f536c4dc00cef4edae7773855c6",
      "wiki/byte_weights.bin": "90f0214915797b0e0852e0fb42cf87a5d366bfd80cef7108e15c6a2690ecf652",
      "wiki/documents.jsonl": "af36ad1b42b0bfca32330d74c0b3519f81a83b8c023bc8b5e8a24142cf7b47b1",
      "wiki/ids.bin": "8103c2711e198a7ce0b210053c45b1bf74d2c1d0a649c3baf894096af5a3b1f5"
    },
    "languages": [
      "eng_Latn",
      "fra_Latn",
      "spa_Latn",
      "por_Latn",
      "cmn_Hani",
      "arb_Arab",
      "hin_Deva",
      "swh_Latn",
      "zul_Latn",
      "xho_Latn",
      "tsn_Latn",
      "sot_Latn",
      "rus_Cyrl",
      "jpn_Jpan",
      "deu_Latn",
      "ibo_Latn"
    ],
    "raw_manifest_sha256": "a7c181fee5bcf540be0c54faa270b8f6d5500faa380046ce877fc0248bf4ebe5",
    "schema": "v4101-lab-native-offsets-coverage-1",
    "splits": {
      "in_mix": {
        "coverage_examples": [],
        "documents": 299,
        "encode_passes": 1,
        "native_decoded_bytes": 1048569,
        "original_bytes": 1048569,
        "roundtrip_document_fraction": 1.0,
        "roundtrip_loss_documents": 0,
        "text_tokens": 260963,
        "unknown_documents": 0,
        "unknown_token_fraction": 0.0,
        "unknown_tokens": 0,
        "zero_token_documents": 0
      },
      "train": {
        "coverage_examples": [],
        "documents": 51131,
        "encode_passes": 1,
        "native_decoded_bytes": 268435222,
        "original_bytes": 268435222,
        "roundtrip_document_fraction": 1.0,
        "roundtrip_loss_documents": 0,
        "text_tokens": 67453486,
        "unknown_documents": 0,
        "unknown_token_fraction": 0.0,
        "unknown_tokens": 0,
        "zero_token_documents": 0
      },
      "wiki": {
        "coverage_examples": [],
        "documents": 820,
        "encode_passes": 1,
        "native_decoded_bytes": 1048572,
        "original_bytes": 1048572,
        "roundtrip_document_fraction": 1.0,
        "roundtrip_loss_documents": 0,
        "text_tokens": 352202,
        "unknown_documents": 0,
        "unknown_token_fraction": 0.0,
        "unknown_tokens": 0,
        "zero_token_documents": 0
      }
    },
    "text_encoding_policy": "Pinned Tokenizer Lab native adapter; no automatic BOS/EOS or chat formatting",
    "tokenizer_sha256": "ecd05f3f980f0d907b7e57135bcebe612007361c4e6d035e68cf474ae7a4ac33"
  },
  "schema": "v4101-lab-native-offsets-coverage-1",
  "status": "available"
}

Scoring text form: NFC-normalized UTF-8
BPB: AVAILABLE

```

| Measurement                              | Result               |
| ---------------------------------------- | -------------------- |
| Initial → final held-out text-token loss | 11.955600 → 3.735931 |

```
Native coverage: {
  "in_mix": {
    "coverage_examples": [],
    "documents": 299,
    "encode_passes": 1,
    "native_decoded_bytes": 1048569,
    "original_bytes": 1048569,
    "roundtrip_document_fraction": 1.0,
    "roundtrip_loss_documents": 0,
    "text_tokens": 260963,
    "unknown_documents": 0,
    "unknown_token_fraction": 0.0,
    "unknown_tokens": 0,
    "zero_token_documents": 0
  },
  "train": {
    "coverage_examples": [],
    "documents": 51131,
    "encode_passes": 1,
    "native_decoded_bytes": 268435222,
    "original_bytes": 268435222,
    "roundtrip_document_fraction": 1.0,
    "roundtrip_loss_documents": 0,
    "text_tokens": 67453486,
    "unknown_documents": 0,
    "unknown_token_fraction": 0.0,
    "unknown_tokens": 0,
    "zero_token_documents": 0
  },
  "wiki": {
    "coverage_examples": [],
    "documents": 820,
    "encode_passes": 1,
    "native_decoded_bytes": 1048572,
    "original_bytes": 1048572,
    "roundtrip_document_fraction": 1.0,
    "roundtrip_loss_documents": 0,
    "text_tokens": 352202,
    "unknown_documents": 0,
    "unknown_token_fraction": 0.0,
    "unknown_tokens": 0,
    "zero_token_documents": 0
  }
}

```