"use strict";

for (const button of document.querySelectorAll(".copy")) {
  if (!navigator.clipboard) continue;
  button.hidden = false;
  button.addEventListener("click", async () => {
    const block = button.closest(".shell").querySelector("code");
    try {
      await navigator.clipboard.writeText(block.textContent);
      button.textContent = "Copied";
    } catch {
      const selection = getSelection();
      selection.selectAllChildren(block);
      button.textContent = "Select & copy";
    }
    setTimeout(() => { button.textContent = "Copy"; }, 2200);
  });
}

const experiment = document.querySelector(".lab #experiment");
if (experiment) loadExperiment().catch(() => {
  // Keep the text summary and CSV link usable when opened offline.
  experiment.hidden = true;
  document.querySelector("#fallback").hidden = false;
});

async function loadExperiment() {
  const response = await fetch("media/surveys.csv");
  if (!response.ok) throw new Error("Survey data unavailable");
  const lines = (await response.text()).trim().split(/\r?\n/);
  const data = new Map(lines.slice(1).map(line => {
    const [stage, ...cells] = line.split(",");
    return [stage, cells.map(Number)];
  }));
  const amount = (stage, col) => data.get(stage)[col].toFixed(2);
  const stages = [
    ["initial", "The survey robot approaches the work area.", () => "All 20 MBq are on the wall. The work probe R has the highest expected rate."],
    ["held", "The loaded pad is still near the wall.", () => `The pad holds ${amount("held", 2)} MBq. It still contributes to the work probe R until the robot drives away.`],
    ["stored", "The released cartridge rests in the first bay.", () => `The robot has delivered the first cartridge. At W the expected rate rose from ${amount("initial", 5)} to ${amount("stored", 5)} counts/s.`],
    ["shield", "The robot sets the screen between the case and monitor P.", () => `The case holds the same load. Placing the screen changes P from ${amount("stored", 6)} to ${amount("shield", 6)} counts/s.`],
    ["final", "The second cartridge drops into the adjacent bay.", () => `The two cartridges hold ${amount("final", 3)} MBq in separate bays. The wall retains ${amount("final", 1)} MBq.`]
  ];
  const buttons = [...experiment.querySelectorAll(".steps button")];
  const frame = document.querySelector("#frame");
  const video = document.querySelector("#demo video");
  const counts = new Intl.NumberFormat("en-US");
  let current;
  function select(index) {
    const [stage, alt, explanation] = stages[index];
    const [duration, ...values] = data.get(stage);
    if (duration !== 20 || values.length !== 9 || !values.every(Number.isFinite)) {
      throw new Error("Invalid survey row");
    }
    current = index;
    buttons.forEach((button, i) => button.setAttribute("aria-pressed", i === index));
    frame.src = "media/" + buttons[index].dataset.photo + ".jpg";
    frame.alt = alt;
    experiment.querySelectorAll("tbody tr").forEach((row, i) => {
      row.cells[1].textContent = values[i + 3].toFixed(2);
      row.cells[2].textContent = counts.format(values[i + 6]);
    });
    experiment.querySelectorAll(".scale i").forEach((bar, i) => {
      bar.style.width = (values[i] / 20 * 100) + "%";
    });
    experiment.querySelectorAll(".keys b").forEach((label, i) => {
      label.textContent = values[i].toFixed(2) + " MBq";
    });
    document.querySelector("#explanation").textContent = explanation();
  }
  buttons.forEach((button, index) => button.addEventListener("click", () => select(index)));
  document.querySelector("#jump").addEventListener("click", () => {
    video.currentTime = Number(buttons[current].dataset.time);
    video.focus({preventScroll: true});
    video.scrollIntoView({block: "center"});
    video.play().catch(() => video.focus());
  });
  select(2);
  document.querySelector("#fallback").hidden = true;
  experiment.hidden = false;
}

const inspection = document.querySelector("#inspection");
if (inspection) {
  const views = [...inspection.querySelectorAll("video")];
  const angles = inspection.querySelector(".angles");
  const controls = [...angles.querySelectorAll("button")];
  const download = inspection.querySelector("a[download]");
  let current = views[0];
  controls.forEach((button, index) => button.addEventListener("click", () => {
    if (current === views[index]) return;
    const time = current.currentTime;
    const playing = !current.paused;
    const previous = current;
    previous.pause();
    previous.hidden = true;
    current = views[index];
    current.hidden = false;
    current.playbackRate = previous.playbackRate;
    if (current.textTracks.length && previous.textTracks.length) {
      current.textTracks[0].mode = previous.textTracks[0].mode;
    }
    if (current.readyState === 0) {
      current.preload = "metadata";
      current.load();
    }
    current.currentTime = time;
    controls.forEach((control, i) => control.setAttribute("aria-pressed", index === i));
    download.href = current.querySelector("source").src;
    if (playing) current.play().catch(() => {});
  }));
  angles.hidden = false;

  const trace = inspection.querySelector(".trace");
  const timeline = trace.querySelector(".timeline");
  const interval = trace.querySelector(".interval");
  const rate = trace.querySelector("strong");
  async function loadTrace() {
    const response = await fetch("media/inspection.csv");
    if (!response.ok) return;
    const lines = (await response.text()).trim().split(/\r?\n/);
    const rows = lines.slice(1).map(line => line.split(",").map(Number));
    if (rows.length !== 24 || rows.some((r, i) =>
      r.length !== 4 || !r.every(Number.isFinite) || r[0] !== i || r[1] !== i + 1 || r[3] < 0)) return;
    const peak = Math.max(...rows.map(r => r[3]));
    if (!peak) return;
    const format = new Intl.NumberFormat("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
    const bars = rows.map(([start, end, distance, value]) => {
      const bar = document.createElement("button");
      bar.type = "button";
      bar.title = start + "–" + end + " s  ·  " + format.format(value) + " counts/s  ·  " +
        distance.toFixed(2) + " m traveled by " + end + " s";
      bar.setAttribute("aria-label", bar.title);
      bar.style.setProperty("--height", (100 * value / peak) + "%");
      bar.addEventListener("click", () => {
        current.currentTime = start;
        update();
      });
      timeline.append(bar);
      return bar;
    });
    function update() {
      const index = Math.min(rows.length - 1, Math.floor(current.currentTime));
      const [start, end, , value] = rows[index];
      bars.forEach((bar, i) => bar.setAttribute("aria-current", i === index));
      interval.textContent = start + "–" + end + " s";
      rate.textContent = format.format(value) + " counts/s";
    }
    views.forEach(view => {
      view.addEventListener("play", update);
      view.addEventListener("timeupdate", update);
      view.addEventListener("seeking", update);
    });
    interval.textContent = "Peak rate";
    rate.textContent = format.format(peak) + " counts/s";
    trace.hidden = false;
  }
  loadTrace().catch(() => { trace.hidden = true; });
}

const mesh = document.querySelector(".cutaway input");
if (mesh) {
  const reveal = () => mesh.parentNode.style.setProperty("--split", mesh.value + "%");
  mesh.addEventListener("input", reveal);
  reveal();
}
for (const video of document.querySelectorAll("video")) {
  video.addEventListener("play", () => {
    for (const other of document.querySelectorAll("video")) {
      if (video !== other) other.pause();
    }
  });
}
