# Training data: three datasets merged into one

| Source | Images | Notes |
|---|---|---|
| [Ultralytics Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe/) | 993 | gloves, boots and goggles classes dropped |
| [Roboflow Construction Hazard Detection](https://universe.roboflow.com/vdc-6wnua/construction-hazard-detection-chopr) | 3,567 | vehicles, cones and machinery classes dropped |
| Our own frames, labelled in Roboflow | 84 | local-style footage the public sets lack |
| **Total** | **4,644** | 3,544 train / 757 val / 343 test |

`merge_ppe.py` maps every source's class names (hardhat, safety_vest, NO-Hardhat, worker, ...) by name to the
five target classes `person, helmet, no_helmet, vest, no_vest`, drops the rest, keeps each source's own
splits and stops on any class name it does not know, so nothing is silently mislabelled.

```
python data/merge_ppe.py --out merged_ppe --src ultra=path/to/construction-ppe --src rf=path/to/roboflow_export --src local=path/to/our_frames
python data/merge_ppe.py ... --inspect     # only print each dataset's classes and how they map
```

Boxes per class after merging: person 8,524 · vest 5,227 · helmet 4,232 · no_vest 4,070 · no_helmet 3,459.

The datasets are not redistributed here; download them from the links above under their own licences.
