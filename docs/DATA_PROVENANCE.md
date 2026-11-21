# Data provenance

A dated log of events that change which raw data exist. Newest last.

## 2026-11-18, 21:54–21:57 IST: original pilot videos deleted to free storage

The team deleted the original videos in 21 upload folders under `data/pilot_recordings/`
to free up storage. Nothing else was deleted: every analysis folder (`trace.csv`,
`summary.json`, `report.md`, run ZIP) was kept. Our code did not delete anything.

- The 21 folders held **13 distinct videos** (about 20.7 GB), identified by the SHA-256
  fingerprint stored in each saved summary. Three videos had been uploaded twice, and four
  videos were analysed for two cassettes each.
- **19 run IDs (20 analyses)** lost their source video. Five folders had no saved analysis,
  so their file name and size are not known.
- `data/pilot_recordings/` is git-ignored, so the deleted files were never in git.
- Later corrections to these runs (the 19 Nov application-time corrections) were recomputed
  from the saved traces. That this gives exactly the same result as re-analysing the video was
  checked on the eight runs re-analysed from video shortly before the deletion. See
  [`recheck_apptime/README.md`](recheck_apptime/README.md) and
  [`recheck_apptime/CORRECTIONS.md`](recheck_apptime/CORRECTIONS.md).

Still on disk after the deletion: `13a758b6…/original.mp4` (KF-003), `75c54c12…/original.mp4`
(not analysed), and two AVI software-test clips (`1c565c77…`, `426f5a35…`).

### Deleted recordings (from the saved metadata)

"Saved file name" is the name the analysis server gave the upload; the phone's own file name
was not recorded (the run ID `DEMO_IMG7704` suggests `IMG_7704` for video `9986910f…`).
The summaries do not store the duration, so the table gives the video time of the last frame
sampled at 1 Hz; the true duration is at most about 1 s longer.

| Upload folder | Run IDs (analysis) | Saved file name | Size (bytes) | Size (GB) | Last sampled frame (video s) | SHA-256 |
|---|---|---|---|---|---|---|
| `001e0075` | DEMO_IMG7704 (7f7a7731) | original.mov | 203,737,196 | 0.20 | 105.0 | `9986910f2fa7907f53419ff41cc5e0279267a0c742d394bd26232b8d16a9cecd` |
| `06568dcb` | none (never analysed) | unknown | unknown | | | |
| `20e39202` | KF-010 (cf1f934d) | original.mov | 2,183,437,231 | 2.18 | 1226.3 | `101568693bcde1a28f2d834c0b2868981b8bce91192f68adbd842564400e768c` |
| `3be35703` | KF-013 (69aaa6af), KF-014 (4ff64e3e) | original.mov | 175,526,221 | 0.18 | 91.0 | `5cb703f72a04d35b88dae4d6b97c0faab8201690f21a441a96244ab2578ce539` |
| `3da7cd04` | KF-016 (bca01091), KF-017 (52be4201) | original.mov | 240,093,177 | 0.24 | 127.0 | `e6d64bb39c25d862e6a2c3ec51148d8f8d1e29e151bb748df11aca9b6e8c0530` |
| `49d08d8b` | KF-018 (d19c2110), KF-019 (b4315833) | original.mov | 243,737,514 | 0.24 | 126.0 | `203bf62ac78700138863bf577732cca848daa8af89fc0a47486b3bce5c53da51` |
| `6a889d3a` | KF-012 (bf8908bb) | original.mov | 1,708,306,138 | 1.71 | 883.2 | `b6309202bf5f6304526a3d7e8d9bf375cca551c4d3b337bb354553b0f453adb2` |
| `7cb2c9c0` | KF-005 (0ad8cf56) | original.mov | 2,343,869,776 | 2.34 | 1206.2 | `497f11f8b4ef740ce6dd019c4ba3d2e3de7b8c23d3cd42a912be1b65bf2be5c2` |
| `83da58f1` | KF-010 (f374fe36) | original.mov | 2,183,437,231 | 2.18 | 1226.3 | `101568693bcde1a28f2d834c0b2868981b8bce91192f68adbd842564400e768c` |
| `887aeec4` | KF-015 (19d57203) | original.mov | 203,737,196 | 0.20 | 105.0 | `9986910f2fa7907f53419ff41cc5e0279267a0c742d394bd26232b8d16a9cecd` |
| `97ee70ad` | KF-004 (c108dce8) | original.mov | 2,570,823,253 | 2.57 | 1323.2 | `c122c98b9bd922a06c14f6eb96fc12b34b679a3c62cac7357dc6cf807ed7ef78` |
| `9eb4efc5` | none (never analysed) | unknown | unknown | | | |
| `a31f4441` | none (never analysed) | unknown | unknown | | | |
| `a7c63877` | KF-009 (5e7fdfb5) | original.mov | 3,618,610,505 | 3.62 | 1226.3 | `f450e8df66fc91ed16c752a040b1b4ceafb2c8f4b0bfabe0c43dc59c1c505c86` |
| `b03a23c7` | KF-011 (2b967075) | original.mov | 1,708,306,138 | 1.71 | 883.2 | `b6309202bf5f6304526a3d7e8d9bf375cca551c4d3b337bb354553b0f453adb2` |
| `ba1875cf` | KF-020 (302b2931), KF-021 (c88f9400) | original.mov | 224,473,312 | 0.22 | 116.0 | `4a5a7d31888796d86496ce56e5f5d2c2fdba6348a85f43e0814a73dfdf99ad6c` |
| `bff0ef87` | KF-008 (09df76e7) | original.mov | 2,432,852,317 | 2.43 | 1251.2 | `82ede582ee22e0206ff2ef56edaed2644721cf20bdb4bfec70a416870b264cfb` |
| `d4306ad8` | KF-006 (7b5c6294) | original.mov | 2,411,343,501 | 2.41 | 1240.2 | `52719738f7b8e0e55f9bb28483f1cfeee098a7e53c9eb9edde6bb7079f8f06da` |
| `d878d5bb` | none (one analysis folder started 11 Oct, no output) | unknown | unknown | | | |
| `e4f118be` | KF-007 (8971aff2) | original.mov | 2,354,560,449 | 2.35 | 1211.2 | `d5ab3cf097ea7cb90af5cdc345b38dc7c5356cf04d527614912bb732148c72ab` |
| `f4334079` | none (never analysed) | unknown | unknown | | | |

### Rule from now on

- The phone app never deletes or moves an original recording. It keeps the original
  read-only next to its analysis and stores its SHA-256, size and duration in
  `recording_settings.json`.
- Every recording is backed up to a second place (Google Drive or an external drive) on the
  day it is made. The phone app's upload screen and `phone_capture/PHONE_APP.md` say so.
