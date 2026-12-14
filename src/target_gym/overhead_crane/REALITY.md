# Overhead crane: the real equipment behind the task

Each source was read on two fetches before a figure from it was used.

- **[S08]** Sorensen, Fisch, Dickerson, Singhose and Glauser, "A
  Multi-Operational-Mode Anti-Sway and Positioning Control for an Industrial
  Bridge Crane", IFAC World Congress 2008, pp. 881-888
  (https://skoge.folk.ntnu.no/prost/proceedings/ifac2008/data/papers/3834.pdf).
  The 30-ton bridge crane at Logan Aluminum: drives programmed to 0.75 m/s and
  0.75 m/s^2; the drives and motors identified as a saturator at 0.75 m/s, a
  reversal switch at 0.038 m/s, a rate limiter of slope 0.63 m/s^2 and a
  second-order block of damping 0.75 at 3.7 rad/s; hook swing damping about
  0.01; Banner LT3 laser range sensors of about 1.2 cm resolution at 50 m; a
  camera image every 70 ms; disturbance-rejection tests at cable lengths from 10
  to 3 m, the swing mostly damped out in about two periods. Its control: a
  positioning loop behind a saturator and rate limiter, an input shaper, and the
  camera's hook offset fed back to the speed command.
- **[S05]** Sorensen, Singhose and Dickerson, IFAC 2005: remote crane
  positioning at Hanford needed better than 4 cm; their shaped and fed-back
  crane reached 1.3 cm.
- **[SIE]** Siemens, SIMOCRANE CeSAR standalone STS/GSU, operating instructions,
  12/2014
  (https://cache.industry.siemens.com/dl/files/030/108600030/att_825709/v1/CeSAR_standalone__STS_GSU__2014-12_en_en-US.pdf).
  Parameter P6, the trolley's set acceleration: "approx. 75% of the maximum
  acceleration (P5)". "Setting the time constant": the delay between set point
  and measured value is "between 50 ms and 200 ms for the SC integrated variant
  and between 250 ms and 450 ms for the CeSAR standalone variant".
- **[P229]** US 8,235,229 B2, "Methods and systems for double-pendulum crane
  control" (https://patents.google.com/patent/US8235229B2/en). The hook and the
  payload on its rigging swing as two modes; with the total length held at 6 m,
  the first mode stays between 0.2040 and 0.2521 Hz while the second varies by
  78 % about its median, and weighs most when the suspension and rigging lengths
  are about equal and falls as the payload-to-hook mass ratio rises. The example
  crane: about 3.8 m of cable, about 2.3 m of rigging, a hook of about 50 kg
  lifting 4.5 and 13.6 kg.
- **[BLS]** US Bureau of Labor Statistics, Occupational Outlook Handbook, crane
  and tower operators: median pay $68,080 a year in May 2025.
- **[R08]** Robertson, ACC 2008, on input shapers' robustness: ZVD
  keeps residual sway under 5 % for frequency errors up to its insensitivity of
  0.28; ZV's is 0.06.
