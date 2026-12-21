# Privacy and Ethics Impact Note: PPE Compliance Monitor

## 1. Purpose and limits

The system exists to **protect** workers. It reminds the site and its safety officer when someone is
in a danger zone without a helmet or vest, so the gap can be fixed before an injury. It is **not** a
tool for discipline, productivity tracking or identifying individuals.

- **No identity:** track IDs are temporary numbers that reset when a worker leaves the view. They are
  never linked to names or employee records.
- **No face recognition:** the system cannot tell who a worker is.

## 2. Data minimisation and privacy

| Measure | How it is implemented |
|---|---|
| Raw video never stored | Frames are processed in memory and discarded. No recording is kept. |
| Faces blurred in every stored image | The head region of **every** person in a snapshot is pixelated and blurred before it is written to disk, not only the worker in violation. A head band from the person box is used instead of a face detector, which can miss small or side-on CCTV faces. |
| Footage stays on site | Everything runs on the local computer. Nothing is sent over the internet, and the dashboard only listens on `127.0.0.1`. |
| Retention | Alert rows and blurred snapshots are deleted automatically after 30 days (`--retention-days`). That is long enough for weekly safety reviews and monthly reports. |
| Access | Only the site safety officer can see the data, through the password-protected dashboard. Exported logs contain no images. |

## 3. Worker consent and transparency

- **Before deployment**, workers and their representatives are told, in Urdu and English, what the
  system detects, what is stored, for how long, and who sees it.
- **Signs** at site entrances and each danger zone say the area is monitored for PPE.
- **New workers** get the same briefing during induction.
- **Concerns** can be raised with the safety officer, and a worker may ask to see alerts about them
  (blurred snapshots).
- **Policy changes:** the contractor's policy, not the software, decides any use of alerts. The
  policy should be agreed with workers before go-live.

## 4. Fairness across clothing and skin tone

Detection may not work equally well for everyone. The main risks:

- **Look-alike clothing:** orange or yellow shirts and caps can be mistaken for vests and helmets.
  This misses real violations but does not blame anyone.
- **Darker clothing and low light:** these can hide a vest.
- **Skin tone:** if the training data under-represents some skin tones, head detections, and with
  them `no_helmet` calls, may be less reliable. Most public PPE data is from outside South Asia.

Mitigations:

1. **More local data:** local site footage was added to training. A larger local set covering
   different workers, clothing and light is the first step after this project.
2. **Low-light enhancement:** this switches on automatically for dark frames.
3. **Human review:** an alert is raised only after a violation lasts 3 s and is smoothed over time.
   Every alert is reviewed by a person, who can mark it as a false alarm.
4. **Fairness audit (proposed):** recall should be reported separately for groups of workers by
   clothing colour and lighting. A gap larger than 5 points means retraining before wider use.

## 5. Risk of punishment instead of protection

The biggest ethical risk is the contractor using alerts to fine, dock pay or dismiss workers. That
would push workers to hide from cameras and would damage trust. Safeguards we recommend:

- **No individual sanctions:** alerts are used for immediate correction (a radio call or a supervisor
  visit) and for site-level trends, never as the sole evidence against an individual.
- **Supply first:** repeated violations in one zone are treated first as a supply or design problem.
  Are helmets available? Are vests too hot?
- **Aggregate reporting:** monthly reports show counts by zone and time, not by person.
- **Precision over volume:** false alarms are tracked (target: fewer than 2 per hour). A system that
  cries wolf both annoys workers and wrongly accuses them.

## 6. Stakeholder balance

| Stakeholder | Interest | How the design responds |
|---|---|---|
| Safety officer | High recall, few missed violations | Low detection threshold, tracking and smoothing |
| Workers | Privacy, fairness, no unfair blame | Blurring, no identity, human review, 30-day deletion |
| Contractor | Low cost, legal compliance | Runs on an existing laptop CPU with free software |
| Regulators | Evidence of a safe-work system, lawful data handling | Retention policy, local-only storage, audit log of reviewed alerts |
