<p align="center">
  <a href="https://vanthienha199.github.io/onecam-multicam/"><img src="docs/media/banner.png" alt="One camera in, a whole crew out. A man plays saxophone, seen from his own camera, from a high corner and from above." width="100%"></a>
</p>

<p align="center">
  <a href="https://vanthienha199.github.io/onecam-multicam/"><b>See it play</b></a> ·
  <a href="https://huggingface.co/spaces/vanthienha199/onecam-multicam"><b>Try it free in your browser</b></a> ·
  <a href="#start">Start</a> ·
  <a href="#how-a-shot-is-checked">How a shot is checked</a> ·
  <a href="#what-went-wrong-in-the-demo">What went wrong</a>
</p>

Film once with your phone on a tripod. An AI video model redraws the take from other places in the room. **onecam-multicam** checks every new shot against your real footage, throws out the ones that fail, and cuts the rest together over your original sound.

https://github.com/user-attachments/assets/58f42560-4e73-4cc6-8c87-f7180bbd5f6d

The small picture is the real video. Everything marked CHECK was drawn by AI. Turn the sound on for "Silent Night". **The music was added afterwards**, because the film clip came without sound, so his fingers do not match the notes.

## Why the check matters

We asked two video editing models for a front view of this man. Both answered with a clean, sharp video from **the same angle**.

![The real frame, then the takes from Gemini Omni Flash 1.2 and Kling O3 Video Edit. All three look the same.](docs/media/rejected.jpg)

*Left to right: the real frame, Gemini Omni Flash 1.2, Kling O3 Video Edit.*

The face matched and the timing matched, so a quick look says it worked. The tool says this instead:

```
$ onecam score source.mp4 take.mp4
    take     face 0.94   sync 0.94 at +0.00s   angle 0.00   jump 1.7x   REJECT
      - camera barely moved (0.00, needs 0.60)
```

## Start

### Free, in your browser

1. Open **[the free page](https://huggingface.co/spaces/vanthienha199/onecam-multicam)** and sign in to Hugging Face. An account is free.
2. Drop in a video of 2 to 20 seconds from a camera that stands still.
3. Pick your cameras and press the button. Each new shot takes about a minute.

You get the finished multicam video with your own sound, and the check result for every shot. Nothing to install.

Hugging Face gives a free account a few minutes of GPU time each day, which is about four new shots. When it runs out, the rest of your video stays on your own camera.

**Want your own copy?** On that page, open the menu with three dots and choose **Duplicate this Space**. It runs under your account with nothing to set up, if your account is older than 30 days and your email is confirmed.

### Free or paid

![The real camera, a free angle, and a paid angle of the same man](docs/media/free_vs_paid.jpg)

*Left to right: the real camera, a free angle from LTX-2.3, a paid angle from Seedance 2.5.*

| | Free | Paid |
|---|---|---|
| Drawn by | LTX-2.3, open weights, on a Hugging Face GPU | Seedance 2.5 through Higgsfield |
| Price | $0, with a daily limit | 15 credits for 5 seconds with 2 new angles |
| Picture | Softer. In one test it drew a pink ghost next to the man | Sharper, and it can go right overhead or down to the floor |
| Good for | Trying ideas, short clips | Videos you want to publish |
| Checking and cutting | the same | the same |

### On your computer

You need Python 3.10 or newer and `ffmpeg`.

```bash
git clone https://github.com/vanthienha199/onecam-multicam
cd onecam-multicam
pip install -e '.[free]'
```

```bash
# free, draws on the page above. Set HF_TOKEN to a read token of your account for more time each day
onecam make myvideo.mp4

# paid, shows the price and asks before it starts
onecam make myvideo.mp4 --backend higgsfield --per-slice 2 \
  --angles overhead high low close --budget 40 \
  --subject "the man: bald head, black glasses, pink hoodie, gold saxophone"

# no AI at all. See where your video would be cut, or check a take from any tool
onecam plan  myvideo.mp4
onecam score source.mp4 take.mp4
```

The result is `multicam.mp4`, plus a `report.json` with every number. Run the same command again and finished shots are kept, so a long video can grow a little each day for free.

| Where the angles come from | What you need | Status |
|---|---|---|
| `--backend free` (default) | `pip install -e '.[free]'` | the page is tested. The command was tested up to the daily limit of a guest, not yet with a token |
| `--backend higgsfield` | the `higgsfield` CLI and a plan | used for the demo above |
| `--backend fal` | `pip install -e '.[fal]'` and `FAL_KEY` | written from the fal docs, **not run yet** |
| `--takes folder/` | clips from any tool, named `s00_high.mp4`, `s01_low.mp4` | covered by the tests |

Cameras you can ask for are `front`, `left`, `right`, `high`, `overhead`, `low`, `close` and `wide`.

## How a shot is checked

| Question | How it is measured | When it fails |
|---|---|---|
| **Same person?** | Every face in the shot is compared with the faces in your footage, and the worst match counts (YuNet and SFace) | below 0.363, the same-person limit published with SFace |
| **Same moment?** | Movement curves of both clips are lined up, after the camera's own motion is removed | more than 0.2 s off |
| **New angle?** | The background is matched to your footage on a flat warp. A crop or a zoom fits perfectly | below 0.60, where 0 is the same view |
| **One clean shot?** | The largest frame-to-frame change against the usual one | more than 9 times |

Each shot gets one of three answers.

- **PASS** means every check ran and was fine.
- **CHECK** means nothing is wrong, but something could not be measured, such as a face out of view or a timing match that chance could explain. These shots are used, and listed for you to watch. Add `--strict` to leave them out.
- **REJECT** means something is wrong. The tool tries again if the budget allows, and otherwise stays on your real camera.

## What went wrong in the demo

The demo is 9.8 seconds long. We asked for eight shots and used four.

| Shot | Model | Face | Timing | Angle | Answer |
|---|---|---|---|---|---|
| Front | Gemini Omni Flash 1.2 | 0.94 | 0.94 | 0.00 | REJECT, same view |
| Front | Kling O3 Video Edit | 0.94 | 0.97 | 0.00 | REJECT, same view |
| Front | Seedance 2.5 | 0.85 | 0.93 | 0.46 | REJECT, barely moved |
| Front, second try | Seedance 2.5 | 0.71 | unclear | 0.57 | REJECT, he turned but the room did not |
| Overhead | Seedance 2.5 | out of view | 0.91 | 1.00 | CHECK, used |
| High corner | Seedance 2.5 | 0.60 | unclear | 0.97 | CHECK, used |
| From the floor | Seedance 2.5 | 0.56 | unclear | 1.00 | CHECK, used |
| Close-up | Seedance 2.5 | 0.63 | unclear | 1.00 | CHECK, used |

The five requests cost 66.75 Higgsfield credits. The four used shots come from three of them, and we joined those by hand with this package's own editor, because the high corner came from an early test.

Things to know before you trust it:

- **The new angles are drawings.** The model never saw the other side of the room, so it made one up. In the close-up there is a gold ring on the mouthpiece that is not real, and some saxophone keys are invented.
- **The checks do not see that.** They look at faces, movement and camera position, not at small objects. Watch every shot yourself.
- **The limits come from one clip.** 0.60 for the angle and 9 for the jump fit these eight shots and the drawn test scenes. Expect to adjust them.
- **Calm scenes are hard to time.** He sways slowly, so three of the four used shots could not be confirmed.
- **The demo does not prove sound sync.** Its music was added to a silent clip. Your own sound is copied without re-encoding, and a test checks that. Lip sync is not checked at all.
- The Seedance shots are 480p, scaled up.
- **The checks missed the pink ghost** in one free shot, for the same reason. It was marked CHECK only because no face was in view.

## Where your video goes

`plan`, `score` and `make --takes` run on your computer and upload nothing. The first `score` downloads two face models and checks their fingerprints.

`make` **uploads your clips** to Hugging Face, Higgsfield or fal.ai, depending on the backend. The free page does the same. The link to an uploaded clip may open without a login. Read their terms first, and do not use it for private footage.

Face numbers are used while the check runs and are not saved. Your key stays in your own environment and is never written to `report.json`.

## Ask first

These tools draw a real person from places no camera stood. Get a clear yes from the people you film before you publish, and say that the angles were made with AI.

## Tests

```bash
pip install -e '.[dev]' && pytest
```

28 tests draw small scenes with a known answer, such as a take that is half a second late, a zoom that pretends to be a new angle, or a hidden cut, and check that the tool finds it. They need no account and no model download.

## Thanks

- [CrossView IC-LoRA](https://huggingface.co/Cseti/LTX2.3-22B_IC-LoRA-CrossView-Prompt) by Cseti, on [LTX-2.3](https://github.com/Lightricks/LTX-2) by Lightricks. [crossview](https://github.com/egebese/crossview) by egebese documented the fal settings that work.
- [one-shot-multicam](https://github.com/apsolut/one-shot-multicam) by apsolut does this well for selfie videos and has a full web app.
- [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) and [SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) from the OpenCV Zoo, downloaded on first use.
- The saxophone clip is [Pexels 8926487](https://www.pexels.com/video/an-elderly-man-playing-a-saxophone-8926487/), used under the [Pexels license](https://www.pexels.com/license/). It is not covered by the MIT license of this code.
- "Silent Night" (Franz Xaver Gruber, 1818) was put together from single alto saxophone notes by the [University of Iowa Electronic Music Studios](https://theremin.music.uiowa.edu/MISaltosaxophone.html), which offers them for any project without restrictions.

MIT, made by Ha Le.
