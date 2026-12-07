() => {
  let localPreview;
  const find = (id) => document.getElementById(id);
  const setStatus = (status, result = {}) => {
    find("assessment-status").textContent = status;
    const label = find("assessment-label");
    label.textContent = result.result || "";
    label.hidden = !result.result;
    find("assessment-measurements").hidden = result.processing_seconds === undefined;
    find("assessment-score").textContent = result.score == null ? "Unavailable" : result.score.toFixed(3);
    find("assessment-time").textContent = result.processing_seconds === undefined
      ? "" : result.processing_seconds.toFixed(2) + " s";
  };
  const fileProblem = (file) => {
    if (!file) return "Choose a video to begin.";
    if (!file.name.toLowerCase().endsWith(".mp4")) return "Choose an MP4 file.";
    if (file.size > 50000000) return "The MP4 exceeds 50 MB.";
    return "";
  };
  document.addEventListener("change", (event) => {
    if (event.target.id !== "clip-file") return;
    if (localPreview) URL.revokeObjectURL(localPreview);
    const file = event.target.files[0];
    const problem = fileProblem(file);
    const preview = find("clip-preview");
    localPreview = problem ? undefined : URL.createObjectURL(file);
    if (localPreview) preview.src = localPreview;
    else {
      preview.removeAttribute("src");
      preview.load();
    }
    preview.hidden = Boolean(problem);
    find("preview-placeholder").hidden = !problem;
    find("assess-clip").disabled = Boolean(problem);
    setStatus(problem || "Ready to analyze.");
  });
  document.addEventListener("click", async (event) => {
    if (event.target.id !== "assess-clip") return;
    const input = find("clip-file");
    const button = find("assess-clip");
    const file = input.files[0];
    const problem = fileProblem(file);
    if (problem) {
      setStatus(problem);
      return;
    }
    button.disabled = true;
    input.disabled = true;
    setStatus("Analyzing the main face…");
    try {
      const response = await fetch(new URL("assess-video", window.location.href), {
        method: "POST",
        headers: {"Content-Type": "application/octet-stream", "X-Video-Filename": "clip.mp4"},
        body: file
      });
      const result = await response.json();
      if (!response.ok) {
        setStatus(result.detail || "The assessment could not start.");
        return;
      }
      setStatus(result.status, result);
    } catch {
      setStatus("The assessment connection was interrupted. Try again.");
    } finally {
      button.disabled = false;
      input.disabled = false;
    }
  });
}
