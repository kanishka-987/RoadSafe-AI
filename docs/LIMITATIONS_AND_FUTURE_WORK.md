# RoadSafe AI — Limitations & Future Work

> **Status Disclaimer:** RoadSafe AI is a **validated software prototype** to the extent supported by automated tests (`81/81` passing) and controlled synthetic demonstrations (`4/4` passing). It is **not** production-certified and **not** an official road-safety compliance authority.

---

## 1. Current Known Limitations

1. **No bundled trained traffic-sign weights or dataset:** `models/weights/` is empty and `data/traffic_signs/` contains `0` images. Real-world detection precision, recall, F1, mAP50, and mAP50-95 are intentionally unreported (`N/A`) until validated Indian traffic-sign YOLO weights are trained or staged.
2. **Heuristic visibility & obstruction analysis:** Condition anomalies (fading, blur, contrast, haze) and vegetation intrusion use explainable OpenCV/NumPy heuristics rather than trained physical-damage or pole/banner segmentation classifiers. Every alert is labelled for manual verification.
3. **IoU-only tracking:** Module 3 associates same-class boxes across consecutive sampled frames by bounding-box overlap without visual appearance embeddings. It cannot guarantee physical identity across long occlusions, fast camera motion, or wide frame gaps.
4. **Placeholder reference standards & sample inventories:** `models/model_config/warning_distance_rules.yaml` marks entries `is_verified_standard: false`, and `data/inventory/sample_inventory.{csv,json}` are marked `SAMPLE_DATA_NOT_AUTHORITATIVE`. Official jurisdiction-specific standards (e.g., IRC:67) must be verified before operational use.
5. **Unvalidated real-world camera calibration:** Distance formulas are verified against exact simulation ground truth and analytical geometry, not a field-calibrated dashcam rig.
6. **Hardware memory headroom:** On 8 GB RAM laptops with concurrent background apps, cold Streamlit startup reached `13.14 s` (`6.10 s` standalone with freer RAM); closing heavy tabs improves responsiveness.
7. **Dual storage maintenance debt:** Overview/Reports/History views currently read primarily from JSON while Geographical Map reads from SQLite (with additive JSON migration).

---

## 2. Planned Future Enhancements

1. **Dataset staging & YOLO training:** Acquire a licensed Indian traffic-sign dataset covering all 17+ priority categories, run leakage-free splitting (`modules.detection.dataset_prep`), train CPU/GPU lightweight weights (`yolov8n`), and publish full held-out test mAP, F1, per-class metrics, and confusion matrix.
2. **Trained condition & obstruction models:** Add lightweight classifiers/segmenters for physical sign damage (rust, peeling, bending) and non-vegetation obstructions (poles, banners, parked vehicles).
3. **Appearance-aware tracking:** Upgrade `SignTrackManager` with lightweight ByteTrack/Re-ID tracking to strengthen cross-occlusion identity.
4. **Field-validated distance & GPS/IMU ingestion:** Support real calibrated dashcam profiles plus NMEA/GPX logs for automated road-chainage alignment.
5. **Unified SQLite reads & role-based audit workflows:** Retire legacy JSON reads after migration verification, extract the shared `utc_now_iso()` helper, and add inspector authentication/approval roles for multi-team deployments.
6. **Authoritative standard packs:** Plug in verified IRC:67 / regional authority warning-distance tables and real GIS road inventories.
