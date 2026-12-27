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
  const stages = [
    ["initial", "The survey robot takes the first reading in room 3.", "All 20 MBq are on the wall. The work probe R has the highest expected rate."],
    ["held", "The pad sweeps across the irregular surface deposit.", "The pad holds 17.93 MBq. It is still near the wall, so the rate at R remains high."],
    ["stored", "The arm lowers the loaded pad toward the case.", "The first delivery moves the source away from the wall. The expected rate at W rises from 2.17 to 178.72 counts/s."],
    ["shield", "The robot carries the raised screen from room 4 for placement in room 1.", "After placement, the expected rate at P falls from 13.22 to 12.21 counts/s. The sampled count rises from 242 to 256 in this particular 20-second window."],
    ["final", "The robot brings the second load to the shielded case.", "The second delivery leaves 0.34 MBq on the wall. The rate at R is lower than at the start, while the rates at W and P are higher."]
  ];
  const buttons = [...experiment.querySelectorAll(".steps button")];
  const frame = document.querySelector("#frame");
  const video = document.querySelector("video");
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
    document.querySelector("#explanation").textContent = explanation;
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
