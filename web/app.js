"use strict";
(() => {
  const MAX_BYTES = 50_000_000;
  const MAX_SECONDS = 60;
  const SAMPLED_FRAMES = 32;
  const $ = (id) => document.getElementById(id);
  const input = $("clip-file");
  const preview = $("clip-preview");
  const bars = $("bars");
  let file = null;
  let previewUrl = null;
  let scan = null;

  const megabytes = (bytes) => (bytes / 1_000_000).toFixed(1) + " MB";
  const duration = (seconds) => {
    const whole = Math.round(seconds);
    return whole < 60 ? whole + (whole === 1 ? " second" : " seconds")
      : Math.floor(whole / 60) + ":" + String(whole % 60).padStart(2, "0");
  };
  const clock = (seconds) => Math.floor(seconds / 60) + ":" + String(Math.floor(seconds % 60)).padStart(2, "0");
  const setState = (state) => { document.body.dataset.state = state; };
  const showError = (message) => {
    $("field-error").textContent = message || "";
    $("field-error").hidden = !message;
  };

  function setStage(id, status, text) {
    const item = $("stage-" + id);
    item.dataset.status = status;
    if (text) item.querySelector(".text").textContent = text;
  }

  function setProgress(fraction, message) {
    $("progress-fill").style.width = Math.round(Math.min(1, fraction) * 100) + "%";
    if (message) $("progress-status").textContent = message;
  }

  function resetStages() {
    setStage("upload", "pending", "Upload");
    setStage("check", "pending", "Check the video");
    setStage("faces", "pending", "Find faces");
    setStage("score", "pending", "Score faces");
    $("stage-wait").hidden = true;
    setProgress(0);
  }

  // Frame timeline: one bar per sampled frame, filled in as faces are found, then sized by score.
  function buildTimeline(total) {
    bars.querySelectorAll(".frame").forEach((frame) => frame.remove());
    const frames = Array.from({length: total}, () => {
      const frame = document.createElement("div");
      frame.className = "frame";
      frame.dataset.s = "pending";
      bars.appendChild(frame);
      return frame;
    });
    scan = {total, frames, faces: [], found: 0, fps: scan ? scan.fps : null};
    $("threshold-line").hidden = true;
    $("legend").hidden = true;
    bars.setAttribute("aria-label", "Sampled frames");
    $("timeline-text").textContent = "Searching " + total + " sampled frames for a face";
    $("timeline").hidden = false;
  }

  function markFrame(event) {
    if (!scan || scan.total !== event.total) buildTimeline(event.total);
    const position = event.done - 1;
    const hasFace = event.found > scan.found;
    scan.found = event.found;
    scan.frames[position].dataset.s = hasFace ? "face" : "noface";
    if (hasFace) scan.faces.push(position);
    if (event.done < event.total) scan.frames[event.done].dataset.s = "searching";
  }

  function scoreTimeline(result, name) {
    const scores = result.frame_scores;
    if (!scan || !scan.frames || scan.faces.length !== scores.length) {
      buildTimeline(scores.length);
      scan.faces = scores.map((_, index) => index);
    }
    const threshold = result.threshold;
    const seekable = Boolean(scan.fps);
    const grown = [];
    scan.faces.forEach((position, index) => {
      const score = scores[index];
      const frame = document.createElement(seekable ? "button" : "div");
      frame.className = "frame";
      frame.dataset.s = "face";
      const side = score >= threshold ? "above" : "below";
      const label = "score " + score.toFixed(3) + ", " + side + " the threshold";
      if (seekable) {
        const seconds = result.frame_indices[index] / scan.fps;
        frame.type = "button";
        frame.setAttribute("aria-label", "Frame at " + clock(seconds) + ", " + label);
        frame.title = clock(seconds) + "  " + score.toFixed(3);
        frame.addEventListener("click", () => {
          preview.pause();
          preview.currentTime = seconds;
        });
      } else {
        frame.title = score.toFixed(3);
      }
      scan.frames[position].replaceWith(frame);
      scan.frames[position] = frame;
      grown.push([frame, side, Math.max(4, score * 100)]);
    });
    requestAnimationFrame(() => requestAnimationFrame(() => grown.forEach(([frame, side, height]) => {
      frame.dataset.s = side;
      frame.style.height = height + "%";
    })));
    $("threshold-line").style.bottom = (threshold * 100).toFixed(1) + "%";
    $("threshold-line").hidden = false;
    $("legend").hidden = false;
    const above = scores.filter((score) => score >= threshold).length;
    bars.setAttribute("aria-label", above + " of " + scores.length + " face frames scored above the threshold");
    const owner = name ? name + "'s score" : "Its score";
    $("timeline-text").textContent = seekable
      ? "Each bar is a sampled frame. " + owner + " sets its height; select one to jump there."
      : "Each bar is a sampled frame. " + owner + " sets its height.";
  }

  // Every bundled model scored the same faces; the main one (first) gives the verdict.
  function showModels(result) {
    const models = result.models && result.models.length ? result.models
      : [{name: result.model, main: true, verdict: result.result, score: result.score,
          threshold: result.threshold, frame_scores: result.frame_scores}];
    const several = models.length > 1;
    $("agreement").textContent = result.agree + " of " + models.length + " models agree.";
    $("agreement").hidden = !several;
    $("compare").hidden = !several;
    $("model-rows").replaceChildren(...models.map((entry) => {
      const row = document.createElement("tr");
      const name = document.createElement("td");
      name.textContent = entry.name;
      if (entry.main) {
        const tag = document.createElement("span");
        tag.className = "main-tag";
        tag.textContent = " main";
        name.append(tag);
      }
      const call = document.createElement("td");
      call.textContent = entry.verdict.replace("Likely ", "");
      call.className = entry.verdict === "Likely face-swapped" ? "v-swapped" : "v-authentic";
      const score = document.createElement("td");
      score.textContent = entry.score.toFixed(3) + (entry.score >= entry.threshold ? " ≥ " : " < ") + entry.threshold.toFixed(3);
      row.append(name, call, score);
      return row;
    }));
    const picker = $("frame-picker");
    const show = (index) => {
      const entry = models[index];
      scoreTimeline({frame_scores: entry.frame_scores, threshold: entry.threshold,
                     frame_indices: result.frame_indices}, entry.name);
      picker.querySelectorAll("button").forEach((button, at) => button.setAttribute("aria-pressed", String(at === index)));
    };
    picker.replaceChildren(...models.map((entry, index) => {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = entry.name;
      button.addEventListener("click", () => show(index));
      return button;
    }));
    picker.hidden = !several;
    show(0);
  }

  function chooseState() {
    setState("choose");
    file = null;
    scan = null;
    input.value = "";
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = null;
    preview.removeAttribute("src");
    preview.load();
    preview.hidden = true;
    $("dropzone").hidden = false;
    $("file-details").hidden = true;
    $("timeline").hidden = true;
    $("frame-picker").hidden = true;
    $("analyze").hidden = true;
    $("progress").hidden = true;
    $("result").hidden = true;
    $("choose-button").textContent = "Choose video";
    showError("");
  }

  function fileProblem(candidate) {
    if (!candidate) return "Choose a video to begin.";
    const isMp4 = candidate.name.toLowerCase().endsWith(".mp4") && (!candidate.type || candidate.type === "video/mp4");
    if (!isMp4) return "Choose an MP4 file.";
    if (candidate.size > MAX_BYTES) return "The MP4 exceeds 50 MB.";
    if (candidate.size === 0) return "The file is empty.";
    return "";
  }

  function useFile(candidate) {
    if (document.body.dataset.state === "analyzing") return;
    const problem = fileProblem(candidate);
    chooseState();
    if (problem) {
      showError(problem);
      return;
    }
    file = candidate;
    previewUrl = URL.createObjectURL(file);
    preview.src = previewUrl + "#t=0.1";
    preview.hidden = false;
    $("dropzone").hidden = true;
    $("file-name").textContent = file.name;
    $("file-meta").textContent = megabytes(file.size);
    $("file-details").hidden = false;
    $("choose-button").textContent = "Choose another video";
    $("analyze").hidden = false;
    setState("ready");
  }

  preview.addEventListener("loadedmetadata", () => {
    if (!file || !Number.isFinite(preview.duration)) return;
    $("file-meta").textContent = duration(preview.duration) + ", " + megabytes(file.size);
    if (preview.duration > MAX_SECONDS + 0.5) {
      showError("Choose a video that is 60 seconds or shorter.");
      $("analyze").hidden = true;
    }
  });

  input.addEventListener("change", () => useFile(input.files[0]));

  const well = $("well");
  ["dragenter", "dragover"].forEach((name) => well.addEventListener(name, (event) => {
    event.preventDefault();
    if (document.body.dataset.state !== "analyzing") well.classList.add("dragging");
  }));
  ["dragleave", "drop"].forEach((name) => well.addEventListener(name, (event) => {
    event.preventDefault();
    well.classList.remove("dragging");
  }));
  well.addEventListener("drop", (event) => useFile(event.dataTransfer.files[0]));

  function handleEvent(event) {
    switch (event.stage) {
      case "received":
        setStage("upload", "done", "Uploaded " + megabytes(event.bytes));
        setStage("check", "active", "Checking the video");
        setProgress(0.25);
        break;
      case "checked": {
        const fps = event.fps ? " at " + Math.round(event.fps) + " fps" : "";
        setStage("check", "done", "Checked: " + duration(event.seconds) + fps);
        setStage("faces", "active", "Finding faces");
        setProgress(0.3, "Finding faces");
        scan = {fps: event.fps};
        buildTimeline(SAMPLED_FRAMES);
        break;
      }
      case "queued":
        $("stage-wait").hidden = false;
        setStage("wait", "active", "Waiting for another analysis to finish");
        break;
      case "loading":
        $("stage-wait").hidden = false;
        setStage("wait", "active", "Loading the model (first run only)");
        break;
      case "faces":
        if (!$("stage-wait").hidden) setStage("wait", "done");
        markFrame(event);
        setStage("faces", "active", "Finding faces in " + event.done + " of " + event.total + " frames");
        setProgress(0.3 + 0.55 * (event.done / event.total));
        break;
      case "scoring": {
        setStage("faces", "done", "Found faces in " + event.faces + " of " + (scan ? scan.total : SAMPLED_FRAMES) + " frames");
        const count = event.count || 1;
        const which = count > 1 ? " (" + event.index + " of " + count + ")" : "";
        setStage("score", "active", "Scoring with " + (event.model || "the model") + which);
        setProgress(0.85 + 0.15 * ((event.index || 1) - 1) / count, "Scoring faces with " + (event.model || "the model"));
        break;
      }
      case "result":
        setProgress(1);
        showResult(event);
        break;
      case "error":
        failAnalysis(event.detail);
        break;
      default:
        break;
    }
  }

  function failAnalysis(message) {
    setState("ready");
    $("progress").hidden = true;
    $("timeline").hidden = true;
    $("analyze").hidden = false;
    showError(message || "The assessment couldn't finish. Try again.");
  }

  function showResult(result) {
    const assessed = result.score !== null && result.score !== undefined;
    const box = $("result");
    box.dataset.verdict = !assessed ? "none" : result.result === "Likely face-swapped" ? "swapped" : "authentic";
    $("verdict").textContent = result.result;
    $("verdict-status").textContent = result.status;
    $("assessed").hidden = !assessed;
    $("tips").hidden = assessed;
    $("how").hidden = !assessed;
    $("note").hidden = !assessed;
    if (assessed) {
      const threshold = result.threshold;
      $("meter-fill").style.width = (result.score * 100).toFixed(1) + "%";
      $("meter-threshold").style.left = (threshold * 100).toFixed(1) + "%";
      $("threshold-label").style.left = (threshold * 100).toFixed(1) + "%";
      $("threshold-label").textContent = "threshold " + threshold.toFixed(3);
      $("fact-score").textContent = result.score.toFixed(3);
      $("fact-faces").textContent = result.usable_crops + " of " + result.sampled_frames;
      $("fact-time").textContent = result.processing_seconds.toFixed(2) + " s";
      $("fact-model").textContent = result.model;
      showModels(result);
    } else {
      $("agreement").hidden = true;
      $("frame-picker").hidden = true;
    }
    if (!assessed && scan && scan.frames) {
      $("timeline-text").textContent = "Only " + result.usable_crops + " of " + result.sampled_frames + " sampled frames had a usable face.";
      $("legend").hidden = true;
    }
    $("progress").hidden = true;
    box.hidden = false;
    setState("result");
    $("verdict").setAttribute("tabindex", "-1");
    $("verdict").focus({preventScroll: true});
  }

  $("analyze").addEventListener("click", () => {
    const problem = fileProblem(file);
    if (problem) {
      showError(problem);
      return;
    }
    showError("");
    resetStages();
    setState("analyzing");
    $("analyze").hidden = true;
    $("result").hidden = true;
    $("progress").hidden = false;
    setStage("upload", "active", "Uploading 0.0 of " + megabytes(file.size));
    setProgress(0, "Uploading the video");

    const request = new XMLHttpRequest();
    let read = 0;
    let finished = false;
    const consume = (final) => {
      const text = request.responseText;
      const end = final ? text.length : text.lastIndexOf("\n") + 1;
      if (end <= read) return;
      for (const line of text.slice(read, end).split("\n")) {
        if (!line.trim()) continue;
        const event = JSON.parse(line);
        if (event.stage === "result" || event.stage === "error") finished = true;
        handleEvent(event);
      }
      read = end;
    };
    request.open("POST", new URL("assess-video", window.location.href));
    request.setRequestHeader("Content-Type", "application/octet-stream");
    request.setRequestHeader("X-Video-Filename", "clip.mp4");
    request.upload.addEventListener("progress", (event) => {
      if (!event.lengthComputable) return;
      setStage("upload", "active", "Uploading " + (event.loaded / 1_000_000).toFixed(1) + " of " + megabytes(event.total));
      setProgress(0.25 * event.loaded / event.total);
    });
    request.addEventListener("progress", () => {
      if (request.status === 200) consume(false);
    });
    request.addEventListener("load", () => {
      if (request.status !== 200) {
        let detail = "";
        try { detail = JSON.parse(request.responseText).detail; } catch { detail = ""; }
        failAnalysis(typeof detail === "string" ? detail : "");
        return;
      }
      try {
        consume(true);
      } catch {
        finished = false;
      }
      if (!finished) failAnalysis("The assessment connection was interrupted. Try again.");
    });
    request.addEventListener("error", () => failAnalysis("The assessment connection was interrupted. Try again."));
    request.send(file);
  });

  $("again").addEventListener("click", () => {
    chooseState();
    input.focus();
  });

  fetch(new URL("model-info", window.location.href))
    .then((response) => response.json())
    .then((info) => {
      if (!info.ready) {
        $("model-line").textContent = "The validated detector checkpoint is pending, so videos can't be analyzed yet.";
        return;
      }
      const describe = (entry) => entry.name + " (training run " + entry.run + ", threshold " + entry.threshold.toFixed(3) + ")";
      const [main, ...others] = info.models;
      $("model-line").textContent = others.length
        ? "This app runs " + describe(main) + ", which gives the verdict, and " +
          others.map(describe).join(" and ") + " for comparison."
        : "This app runs " + describe(main) + ".";
    })
    .catch(() => { $("model-line").textContent = "The detector details couldn't be loaded."; });

  chooseState();
})();
