"""Face-swap video detector for Streamlit Community Cloud. Same models and scoring as app.py (deepfake.service)."""
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

import altair as alt
import pandas as pd
import streamlit as st

from deepfake import service
from deepfake.bundle import MODEL_NAMES

INK, MUTED, LINE, RAISED = "#C9F5D6", "#6E9C7C", "#1F3326", "#16221A"
ATTENTION, SUCCESS = "#FFC145", "#3DDC84"
STYLE = """
<style>
@font-face { font-family: "Plex Mono"; src: url("app/static/IBMPlexMono-Regular.woff2") format("woff2"); font-weight: 400; }
@font-face { font-family: "Plex Mono"; src: url("app/static/IBMPlexMono-Medium.woff2") format("woff2"); font-weight: 500; }
@font-face { font-family: "Plex Mono"; src: url("app/static/IBMPlexMono-SemiBold.woff2") format("woff2"); font-weight: 600; }
.fs, .fs * { font-family: "Plex Mono", ui-monospace, monospace; font-variant-numeric: tabular-nums; }
.fs-bar { display: flex; justify-content: space-between; align-items: baseline; padding-bottom: 12px;
          border-bottom: 1px solid #1F3326; margin-bottom: 8px; }
.fs-wordmark { font-weight: 500; font-size: 16px; color: #C9F5D6; }
.fs-prompt { color: #3DDC84; }
.fs-muted { color: #6E9C7C; }
.fs-small { font-size: 12px; }
.fs-well { aspect-ratio: 16 / 10; display: grid; place-items: center; text-align: center; color: #6E9C7C;
           background: #0E1510; border: 1px solid #1F3326; border-radius: 4px; }
.fs-verdict { font-size: 28px; font-weight: 600; line-height: 1.15; margin: 4px 0; }
.fs-verdict.swapped { color: #FFC145; } .fs-verdict.authentic { color: #3DDC84; } .fs-verdict.none { color: #C9F5D6; }
.fs-meter { position: relative; height: 6px; background: #16221A; border-radius: 1px; margin: 16px 0 4px; }
.fs-meter-fill { height: 100%; border-radius: 1px; }
.fs-meter-mark { position: absolute; top: -5px; width: 2px; height: 16px; background: #C9F5D6; transform: translateX(-1px); }
.fs-scale { position: relative; height: 1.4em; font-size: 12px; color: #6E9C7C; }
.fs-scale span { position: absolute; top: 0; white-space: nowrap; }
.fs-facts { display: grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr)); gap: 8px 16px;
            padding-top: 12px; margin-top: 8px; border-top: 1px solid #1F3326; }
.fs-facts div div:first-child { color: #6E9C7C; font-size: 12px; }
.fs-facts div div:last-child { color: #C9F5D6; font-weight: 500; }
.fs-models { width: 100%; border-collapse: collapse; font-size: 12px; margin-top: 4px; }
.fs-models th { color: #6E9C7C; font-size: 12px; font-weight: 400; text-align: left; }
.fs-models th, .fs-models td { padding: 6px 6px 6px 0; border-bottom: 1px solid #1F3326; white-space: nowrap; }
.fs-swapped { color: #FFC145; } .fs-authentic { color: #3DDC84; }
.fs-about td, .fs-about th { padding: 6px 16px 6px 0; border-bottom: 1px solid #1F3326; text-align: left; font-weight: 400; }
.fs-about thead th { color: #6E9C7C; font-size: 12px; }
</style>
"""
HOW_TO_READ = """
- The score is the model's average fake probability over the face frames it used: near 0 looks authentic, near 1 looks swapped.
- The verdict comes from GenD-CLIP. It compares the score with a threshold chosen on validation videos before testing.
- All the models score the same faces, each against its own threshold. GenD-CLIP leads because it held up best on videos unlike its training data; the others are there to compare.
- Each bar in the chart is one sampled frame, and the dashed line is the threshold. Mostly tall bars mean a steady signal; a few tall bars mean only some moments drove the result.
- Only the main face is checked. Lip-sync edits, cloned voices and edits elsewhere in the frame aren't detected.
"""


@st.cache_resource(show_spinner=False)
def start_loading():
    """Load the models in the background once per server, so they're ready by the time someone clicks Analyze."""
    if (service.demo_bundle() / "demo.json").is_file():
        Thread(target=service.warm_up, daemon=True).start()
    return True


def bundled_models():
    try:
        config = service.read_bundle()
    except (FileNotFoundError, KeyError, ValueError):
        return []
    return [{"name": MODEL_NAMES.get(entry["model"], entry["model"]), "run": entry["run"],
             "threshold": entry["threshold"], "main": entry["main"]} for entry in config["models"]]


def seconds_text(seconds):
    whole = round(seconds)
    return f"{whole} second" if whole == 1 else f"{whole} seconds"


def run_analysis(upload):
    """Validate the upload, then find faces and score them with every model, showing live progress."""
    with TemporaryDirectory(prefix="face-swap-upload-") as directory:
        path = Path(directory) / "upload.mp4"
        path.write_bytes(upload.getvalue())
        try:
            details = service.validate_video(path)
        except ValueError as exc:
            st.error(str(exc))
            return None
        status = st.status("Analyzing the video", expanded=True)
        status.write(f"✓ Checked: {seconds_text(details['seconds'])}"
                     + (f" at {round(details['fps'])} fps" if details["fps"] else ""))
        bar = status.progress(0.0, text="Finding faces")

        def emit(event):
            if event["stage"] == "queued":
                status.update(label="Waiting for another analysis to finish")
            elif event["stage"] == "loading":
                status.update(label="Loading the models (first run only)")
            elif event["stage"] == "faces":
                status.update(label="Analyzing the video")
                bar.progress(0.8 * event["done"] / event["total"],
                             text=f"Finding faces in {event['done']} of {event['total']} frames")
            elif event["stage"] == "scoring":
                which = f" ({event['index']} of {event['count']})" if event["count"] > 1 else ""
                bar.progress(0.8 + 0.2 * (event["index"] - 1) / event["count"],
                             text=f"Scoring {event['faces']} faces with {event['model']}{which}")

        try:
            result = service.assess(path, emit)
        except Exception:
            service.log.exception("Assessment failed")
            status.update(label="The assessment couldn't finish", state="error")
            st.error("The detector could not process the video right now. Try again.")
            return None
        bar.progress(1.0, text=f"Found faces in {result['usable_crops']} of {result['sampled_frames']} frames")
        status.update(label="Analysis finished", state="complete", expanded=False)
    return result | {"fps": details["fps"]}


def frame_chart(result, entry):
    times = [index / result["fps"] for index in result["frame_indices"]] if result["fps"] else None
    table = pd.DataFrame({
        "frame": result["frame_indices"],
        "x": times if times else list(range(1, len(entry["frame_scores"]) + 1)),
        "score": entry["frame_scores"],
    })
    table["side"] = ["above threshold" if score >= entry["threshold"] else "below" for score in table["score"]]
    x_title = "time in the video (seconds)" if times else "sampled frame"
    bars = alt.Chart(table).mark_bar(size=8, cornerRadiusTopLeft=1, cornerRadiusTopRight=1).encode(
        x=alt.X("x:Q", title=x_title),
        y=alt.Y("score:Q", title=f"{entry['name']} score", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("side:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=["above threshold", "below"], range=[ATTENTION, SUCCESS])),
        tooltip=[alt.Tooltip("x:Q", title=x_title, format=".1f"), alt.Tooltip("score:Q", format=".3f")],
    )
    rule = alt.Chart(pd.DataFrame({"threshold": [entry["threshold"]]})).mark_rule(
        color=INK, strokeDash=[4, 3], opacity=0.7).encode(y="threshold:Q")
    return (bars + rule).properties(height=190, background="transparent").configure_view(strokeWidth=0).configure_axis(
        labelColor=MUTED, titleColor=MUTED, gridColor=LINE, domainColor=LINE, tickColor=LINE,
        labelFont="Plex Mono", titleFont="Plex Mono", titleFontWeight=400,
    ).configure_legend(labelColor=MUTED, labelFont="Plex Mono", symbolType="square")


def show_verdict(result):
    assessed = result["score"] is not None
    kind = "none" if not assessed else "swapped" if result["result"] == "Likely face-swapped" else "authentic"
    parts = [f'<div class="fs"><div class="fs-verdict {kind}">{escape(result["result"])}</div>',
             f'<div class="fs-muted">{escape(result["status"])}</div>']
    models = result["models"]
    if assessed and len(models) > 1:
        parts.append(f'<div style="margin-top:8px">{result["agree"]} of {len(models)} models agree.</div>')
    if assessed:
        fill = ATTENTION if kind == "swapped" else SUCCESS
        at = result["threshold"] * 100
        parts.append(
            f'<div class="fs-meter"><div class="fs-meter-fill" style="width:{result["score"] * 100:.1f}%;background:{fill}"></div>'
            f'<div class="fs-meter-mark" style="left:{at:.1f}%"></div></div>'
            f'<div class="fs-scale"><span style="left:0">0</span>'
            f'<span style="left:{at:.1f}%;transform:translateX(-50%)">threshold {result["threshold"]:.3f}</span>'
            f'<span style="right:0">1</span></div>'
            '<div class="fs-facts">'
            f'<div><div>Score</div><div>{result["score"]:.3f}</div></div>'
            f'<div><div>Faces used</div><div>{result["usable_crops"]} of {result["sampled_frames"]}</div></div>'
            f'<div><div>Time</div><div>{result["processing_seconds"]:.2f} s</div></div>'
            f'<div><div>Model</div><div>{escape(result["model"])}</div></div></div>')
        if len(models) > 1:
            rows = "".join(
                f'<tr><td>{escape(entry["name"])}{" <span class=fs-muted>main</span>" if entry["main"] else ""}</td>'
                f'<td class="{"fs-swapped" if entry["verdict"] == "Likely face-swapped" else "fs-authentic"}">'
                f'{entry["verdict"].replace("Likely ", "")}</td>'
                f'<td>{entry["score"]:.3f} {"≥" if entry["score"] >= entry["threshold"] else "<"} {entry["threshold"]:.3f}</td></tr>'
                for entry in models)
            parts.append(
                '<div class="fs-muted fs-small" style="margin-top:16px">All models</div>'
                f'<div style="overflow-x:auto"><table class="fs-models"><thead><tr><th>Model</th><th>Verdict</th>'
                f'<th>Score</th></tr></thead><tbody>{rows}</tbody></table></div>'
                '<div class="fs-muted fs-small" style="margin-top:8px">Each score is compared with that model\'s own '
                "threshold. The CNNs flagged most real videos as fake on a dataset they didn't see in training, "
                "so GenD-CLIP gives the verdict.</div>")
        parts.append('<div class="fs-muted" style="margin-top:12px">Not proof. Check the source and context too.</div>')
    else:
        parts.append('<div style="margin-top:12px">Try a clip where:</div><ul class="fs-muted">'
                     "<li>One face is large and facing the camera.</li>"
                     "<li>The face is visible for most of the clip.</li>"
                     "<li>Lighting is even and the video isn't heavily compressed.</li></ul>")
    st.markdown("".join(parts) + "</div>", unsafe_allow_html=True)
    if assessed:
        with st.expander("How to read this"):
            st.markdown(HOW_TO_READ)


def show_about(models):
    st.markdown("### About the model")
    if models:
        describe = [f"{entry['name']} (training run {entry['run']}, threshold {entry['threshold']:.3f})" for entry in models]
        line = (f"This app runs {describe[0]}, which gives the verdict, and {' and '.join(describe[1:])} for comparison."
                if len(describe) > 1 else f"This app runs {describe[0]}.")
    else:
        line = "The validated detector checkpoint is pending, so videos can't be analyzed yet."
    st.markdown(
        f'<div class="fs"><p class="fs-muted">{escape(line)}</p>'
        "<p>Up to 32 frames are sampled evenly from the video. In each one, RetinaFace finds the largest face, which is "
        "aligned, cropped and scored. At least 8 usable face frames are needed for a result.</p>"
        "<p>The detectors were trained on face crops from 20,036 videos (HiDF, RTFS-10K and SDFVD) and tested on "
        "held-out HiDF videos and on DeepfakeTIMIT, a dataset none of them saw in training.</p>"
        '<table class="fs-about"><thead><tr><th>Model</th><th>HiDF</th><th>DeepfakeTIMIT</th><th>AUROC</th></tr></thead><tbody>'
        "<tr><td>EfficientNet-B0</td><td>0.970</td><td>0.568</td><td>0.616</td></tr>"
        "<tr><td>Xception</td><td>0.970</td><td>0.635</td><td>0.710</td></tr>"
        "<tr><td>GenD-CLIP</td><td>1.000</td><td>0.728</td><td>0.976</td></tr></tbody></table>"
        '<p class="fs-muted fs-small">Test accuracy at each model\'s validation threshold, and DeepfakeTIMIT AUROC.</p>'
        "<p>On DeepfakeTIMIT, GenD-CLIP flagged no real videos but missed more than half of the swapped ones at its "
        "original threshold. Scores on videos unlike the training data are less reliable. The score reflects the "
        "model's face-swap assessment. It doesn't measure certainty or check the rest of the video.</p>"
        '<p class="fs-muted">Your video is only held in memory for your session and is never saved.</p></div>',
        unsafe_allow_html=True)


def main():
    st.set_page_config(page_title="Face-swap video detector", layout="wide")
    st.markdown(STYLE, unsafe_allow_html=True)
    start_loading()
    models = bundled_models()
    st.markdown('<div class="fs fs-bar"><span class="fs-wordmark"><span class="fs-prompt">&gt;</span> faceswap --scan</span>'
                '<span class="fs-muted fs-small">About the model is at the bottom</span></div>', unsafe_allow_html=True)

    left, right = st.columns([1.25, 1], gap="large")
    with right:
        st.markdown("## Face-swap video detector")
        st.markdown('<p class="fs fs-muted">Finds the main face in a short video and scores whether it may have been '
                    "swapped.</p>", unsafe_allow_html=True)
        upload = st.file_uploader("Choose video", type=["mp4"], help="MP4, up to 50 MB and 60 seconds")
        if upload is None or st.session_state.get("file_id") != upload.file_id:
            st.session_state.pop("result", None)
            st.session_state["file_id"] = upload.file_id if upload else None
        if upload is not None and not models:
            st.error("The validated detector checkpoint is pending, so videos can't be analyzed yet.")
        elif upload is not None and st.button("Analyze video", type="primary"):
            st.session_state["result"] = run_analysis(upload)
        result = st.session_state.get("result")
        if result:
            show_verdict(result)

    with left:
        if upload is not None:
            st.video(upload)
        else:
            st.markdown('<div class="fs fs-well"><div>Choose an MP4 to preview it here<br>'
                        '<span class="fs-small">MP4, up to 50 MB and 60 seconds</span></div></div>',
                        unsafe_allow_html=True)
        if result and result["score"] is not None:
            names = [entry["name"] for entry in result["models"]]
            chosen = st.radio("Frame scores for", names, horizontal=True) if len(names) > 1 else names[0]
            entry = result["models"][names.index(chosen)]
            st.altair_chart(frame_chart(result, entry), theme=None, use_container_width=True)
            above = sum(score >= entry["threshold"] for score in entry["frame_scores"])
            st.markdown(f'<p class="fs fs-muted fs-small">{above} of {len(entry["frame_scores"])} face frames scored '
                        f'above {escape(entry["name"])}\'s threshold. Each bar is one sampled frame.</p>',
                        unsafe_allow_html=True)
        elif result:
            st.markdown(f'<p class="fs fs-muted fs-small">Only {result["usable_crops"]} of {result["sampled_frames"]} '
                        "sampled frames had a usable face.</p>", unsafe_allow_html=True)

    st.divider()
    show_about(models)


main()
