# Grade test shots (former calibration video)

Eighteen still shots, gathered in calibration.mkv. They were used to calibrate the adaptive grade, retired along with
it (the player only keeps the guided anime grade). The video is no longer shipped with the player: it stays here as a
test clip (tools/ring/banding.py, visual grade comparisons).

Each shot lasts 6 s (eighteen shots, 108 s, one chapter per shot): 1920x1080, 24 frames per second, H.264 4:2:0
(crf 8, tune stillimage), BT.709 limited range like an episode, a key frame at the start of each shot. The sources are
10-bit HEVC Blu-rays (H.264 WEB-DLs for Re:Zero, Slime and Black Clover); in each original shot, the frame kept is the
stillest one of the shot (mean difference with the previous and next frames), away from cuts, fades and text. No
burned-in subtitles.

The first five shots are required: they hold both ends of the curve, its middle, skin, and the highlights of a bright
scene. The next thirteen are extras.

| Shot (time in calibration.mkv) | Series, episode | Time |
|---|---|---|
| 1 · Night glow (0:03) | Akudama Drive, season 1, episode 1 | 00:09:20.084 |
| 2 · Dim skin (0:09) | Weathering with You (Tenki no Ko), film | 01:13:08.919 |
| 3 · Day skin (0:15) | Weathering with You, film | 00:35:15.460 |
| 4 · Sky sun (0:21) | Violet Evergarden, season 1, episode 1 | 00:15:05.043 |
| 5 · Bright lamps (0:27) | Akudama Drive, season 1, episode 1 | 00:14:06.126 |
| 6 · Fog spots (0:33), extra | Akudama Drive, season 1, episode 1 | 00:19:06.920 |
| 7 · Forest (0:39), extra | Frieren, season 1, episode 1 | 00:07:27.250 |
| 8 · White skin (0:45), extra | Violet Evergarden, season 1, episode 1 | 00:03:18.376 |
| 9 · Fireworks (0:51), extra | Weathering with You, film | 00:40:04.001 |
| 10 · Warm dark (0:57), extra | Frieren, season 1, episode 1 | 00:22:22.628 |
| 11 · Dusk (1:03), extra | Your Name (Kimi no Na wa), film | 01:17:17.250 |
| 12 · Blue dragon (1:09), extra | Re:Zero, season 4, episode 18 | 00:00:30.751 |
| 13 · Dark stairs (1:15), extra | Re:Zero, season 4, episode 18 | 00:07:30.042 |
| 14 · Glowing horn (1:21), extra | Re:Zero, season 4, episode 18 | 00:16:26.042 |
| 15 · Pink sky (1:27), extra | Tensei Shitara Slime Datta Ken, season 4, episode 24 | 00:18:20.375 |
| 16 · Valley light (1:33), extra | Tensei Shitara Slime Datta Ken, season 4, episode 24 | 00:18:38.042 |
| 17 · Fire wall (1:39), extra | Black Clover, season 2, episode 5 | 00:13:16.083 |
| 18 · Chain light (1:45), extra | Black Clover, season 2, episode 5 | 00:13:21.210 |
