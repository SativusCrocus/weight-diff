const $ = (s) => document.querySelector(s),
  weight = document.body.className === "weight";
let worker, report;
const statusLine = $("#status"),
  output = $("#result"),
  file = $("input"),
  btn = $("#run");
function clear() {
  worker?.terminate();
  report = null;
  output.hidden = true;
  btn.disabled = false;
  statusLine.textContent = file.files[0]?.name || "Synthetic example ready";
}
file.onchange = clear;
if ($("#query")) $("#query").oninput = clear;
$("#reset").onclick = () => {
  file.value = "";
  if ($("#query")) $("#query").value = "entry-003";
  clear();
};
$("#run").onclick = () => {
  clear();
  btn.disabled = true;
  statusLine.textContent = "Processing locally…";
  worker = new Worker("worker.js");
  worker.onerror = () => {
    clear();
    statusLine.textContent = "Worker failed. Reload and try again.";
  };
  worker.onmessage = ({ data }) => {
    clear();
    if (data.error) {
      statusLine.textContent = data.error;
      return;
    }
    report = data;
    statusLine.textContent =
      (report.source === "local" ? "Local file" : "Synthetic example") +
      " · Complete";
    $("#headline").textContent = weight
      ? report.blocks === report.bf16Like
        ? "BF16-like sample"
        : "Review distribution"
      : report.lookup;
    $("#metrics").replaceChildren();
    for (const [key, val] of Object.entries(
      weight
        ? {
            "Sampled blocks": report.blocks + " / " + report.available,
            "Mean unique": report.meanUnique,
            "Entropy (bits)": report.entropy,
            "≤16 unique": report.lowDiversity,
          }
        : {
            Records: report.records,
            Bytes: report.bytes,
            Chunks: report.chunks,
            "Chunk 0": "Verified",
          },
    )) {
      const node = document.createElement("div");
      node.textContent = key;
      const b = document.createElement("strong");
      b.textContent = val;
      node.append(b);
      $("#metrics").append(node);
    }
    $("#detail").textContent = weight
      ? "17–64 unique: " +
        report.moderate +
        "   /   BF16-like: " +
        report.bf16Like +
        "   /   Other: " +
        report.other +
        "   /   Skipped tensors: " +
        report.skipped
      : "BLAKE3 root · " + report.merkleRoot;
    $("#scope").textContent = report.scope;
    output.hidden = false;
  };
  worker.postMessage([file.files[0], $("#query")?.value]);
};
$("#save").onclick = () => {
  if (!report) return;
  const a = document.createElement("a");
  a.href = URL.createObjectURL(
    new Blob([JSON.stringify(report, null, 2)], { type: "application/json" }),
  );
  a.download = (weight ? "weight-diff" : "clean-corpus") + "-report.json";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 3000);
};
const dialog = $("dialog"),
  video = $("video");
const stories = {
  launch: [
    [0, "Introduction", weight ? "A checkpoint label cannot establish how the weights were produced." : "Check an opt-out identifier against local training records."],
    [6, "Input", weight ? "Select a BF16 SafeTensors file or try the built-in example." : "The example dataset contains 2,048 synthetic records."],
    [13, "Workflow", weight ? "A worker samples complete blocks and measures their diversity and entropy." : "A worker builds a BLAKE3 root and checks a keyed Bloom filter."],
    [21, "Results", weight ? "32 of 256 sample blocks have at most 16 distinct values. The other 224 are BF16-like." : "Two searches have different outcomes. The input bytes and root remain the same."],
    [30, "Review", weight ? "All eight control blocks look BF16-like. This cannot prove model identity." : "Check possible matches in the original records because Bloom filters can return false positives."],
    [39, "Export", "Save an unsigned JSON summary locally. The Rust command-line tools support signed receipts."],
    [47, "Finish", "Close the player to try the example in the workspace."],
  ],
  tour: [
    [0, "Open", weight ? "Open the checkpoint scanner." : "Open the dataset review workspace."],
    [5, "Run", weight ? "Choose Run scan to analyse the synthetic checkpoint." : "Leave entry-003 in the field and choose Build report."],
    [11, "Read", weight ? "32 of 256 blocks need review. Low diversity can occur naturally." : "Two chunks include 2,048 records. Check the possible match in the source."],
    [18, "Repeat", weight ? "Use Choose local file to select a synthetic control and run the scan again." : "Replace entry-003 with entry-9000 and rebuild the report."],
    [25, "Compare", weight ? "Each of the eight control blocks has 128 distinct values." : "No indexed match. Check the unchanged root. Substrings or nested fields may be missed."],
    [33, "Export", "Select Export JSON to save the full unsigned summary. The film shows an excerpt."],
    [40, "Worker", weight ? "Only the sampled matrix prefixes contribute to this report." : "Neither the query nor the source text appears in the browser export."],
    [47, "Finish", "Close the player to try the example in the workspace."],
  ],
};
function showFilm(key, play) {
  const chapters = $(".chapters");
  const story = stories[key];
  $("#film-title").textContent = key === "tour" ? "Guided walkthrough" : "Product film";
  video.poster = key + ".jpg";
  video.src = key + ".mp4";
  chapters.replaceChildren();
  for (const [time, label] of story) {
    const button = document.createElement("button");
    button.textContent = "0:" + String(time).padStart(2, "0") + "  " + label;
    button.onclick = () => {
      video.currentTime = time;
      video.play().catch(() => {});
    };
    chapters.append(button);
  }
  let current = -1;
  video.ontimeupdate = () => {
    const index = story.findLastIndex(([time]) => video.currentTime >= time);
    if (index < 0 || index === current) return;
    current = index;
    Array.from(chapters.children).forEach((button, i) =>
      button.setAttribute("aria-current", String(i === index))
    );
    $(".description").textContent = story[index][2];
  };
  video.ontimeupdate();
  if (!dialog.open) dialog.showModal();
  if (play) video.play().catch(() => {});
}
for (const b of document.querySelectorAll("[data-film]"))
  b.onclick = () => showFilm(b.dataset.film, true);
function openLinkedFilm() {
  if (location.hash === "#watch-tour") showFilm("tour", false);
  if (location.hash === "#watch-launch") showFilm("launch", false);
}
window.addEventListener("hashchange", openLinkedFilm);
openLinkedFilm();
$("#close").onclick = () => dialog.close();
dialog.onclose = () => {
  video.ontimeupdate = null;
  video.pause();
  video.removeAttribute("src");
  video.load();
  if (location.hash.startsWith("#watch-")) {
    history.replaceState(null, "", "#films");
    $("#films").scrollIntoView();
  }
};
$("#motion").onclick = () => {
  const off = document.body.classList.toggle("paused");
  $("#motion").textContent = off ? "Play motion" : "Pause motion";
};
