# Test footage

No site footage could be collected for the project, so the system was tested on four free Pexels clips.
They are not stored in the repository. Get them and the 1080p copies with:

```
python footage/get_clips.py
```

| File | Scene | Expected | Zones |
|---|---|---|---|
| `pexels_41633803.mp4` | Rooftop site, workers in caps and sun hats, no PPE (vertical video) | alerts | `zones_41633803.json`: slab edge, mixer area |
| `pexels_8965526.mp4` | Two workers in helmets and vests at an excavation (vertical video) | no alerts | `zones_8965526.json`: excavation |
| `pexels_5434223.mp4` | Workers in helmets and vests indoors (1920x1080) | no alerts | whole frame |
| `pexels_4553807.mp4` | Night aerial view of a crowd on a road | low-light enhancement on | `zones_4553807.json`: access road |

Zones are polygons in fractions of the frame width and height, so they work at any resolution.
Draw new ones with `python deploy/draw_zones.py --source <video>`.
