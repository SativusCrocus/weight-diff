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
for (const b of document.querySelectorAll("[data-film]"))
  b.onclick = () => {
    video.src = b.dataset.film + ".mp4";
    dialog.showModal();
    video.play().catch(() => {});
  };
$("#close").onclick = () => dialog.close();
dialog.onclose = () => {
  video.pause();
  video.removeAttribute("src");
  video.load();
};
$("#motion").onclick = () => {
  const off = document.body.classList.toggle("paused");
  $("#motion").textContent = off ? "Play motion" : "Pause motion";
};
