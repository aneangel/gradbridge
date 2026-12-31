const byId = id => document.getElementById(id);
const slider = byId("stiffness");
const step = byId("step");
const samples = Array.from({length: 121}, (_, i) => i / 40);
const positions = k => samples.map(t => Math.cos(Math.sqrt(k) * t));
const target = positions(4);
let gradient = 0;

function plot(values) {
  return values.map((x, i) => (i ? "L" : "M") + (35 + i * 453 / 120) + " " + (114 - 94 * x)).join(" ");
}

function update() {
  const k = slider.valueAsNumber;
  const values = positions(k);
  let loss = 0;
  gradient = 0;
  samples.forEach((t, i) => {
    const error = values[i] - target[i];
    loss += error ** 2 / samples.length;
    gradient -= error * t * Math.sin(Math.sqrt(k) * t) / (Math.sqrt(k) * samples.length);
  });
  byId("prediction").setAttribute("d", plot(values));
  byId("k").textContent = k.toFixed(2);
  byId("loss").textContent = loss.toFixed(5);
  byId("grad").textContent = gradient.toFixed(5);
  step.disabled = Math.abs(k - 4) < 0.005;
  byId("direction").textContent = step.disabled ? "The curves match. Try a different stiffness." :
    gradient < 0 ? "A negative gradient means a stiffer spring would reduce the error." :
    "A positive gradient means a softer spring would reduce the error.";
  step.textContent = step.disabled ? "Target reached" : "Take a gradient step";
  byId("notice").textContent = "Stiffness " + k.toFixed(2) + ", error " + loss.toFixed(5) + ", gradient " + gradient.toFixed(5);
}

byId("target").setAttribute("d", plot(target));
slider.addEventListener("input", update);
step.addEventListener("click", () => {
  slider.valueAsNumber -= 2 * gradient;
  update();
  if (step.disabled) byId("reset").focus();
});
byId("reset").addEventListener("click", () => {
  slider.value = slider.defaultValue;
  update();
});
update();

document.querySelectorAll("pre").forEach(pre => {
  const box = document.createElement("div");
  box.className = "snippet";
  pre.before(box);
  const copy = document.createElement("button");
  copy.className = "copy";
  copy.textContent = "Copy";
  copy.setAttribute("aria-label", "Copy " + (pre.firstChild.id === "install" ? "install command" : "Python example"));
  box.append(copy, pre);
  copy.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(pre.textContent);
      copy.textContent = "Copied";
    } catch {
      const range = document.createRange();
      range.selectNodeContents(pre);
      window.getSelection().removeAllRanges();
      window.getSelection().addRange(range);
      copy.textContent = "Selected";
    }
    setTimeout(() => { copy.textContent = "Copy"; }, 1800);
  });
});

const timings = [
  [1393.76, 1392.12, 94.29, 92.75],
  [1556.61, 1560.08, 126.69, 126.31],
  [5413.19, 5398.62, 176.10, 168.37],
  [5920.55, 5924.76, 279.56, 276.55],
  [10938.58, 11322.11, 257.85, 247.81],
  [12803.76, 12721.49, 435.77, 442.69],
  [24612.18, 24832.73, 725.80, 743.47]
];

function showTimes() {
  const times = timings[byId("workload").selectedIndex];
  document.querySelectorAll(".times div").forEach((row, i) => {
    row.querySelector("strong").textContent = (times[i] / 1000).toFixed(3) + " ms";
    row.style.setProperty("--length", times[i] / Math.max(...times) * 100 + "%");
  });
  byId("gain").textContent = "The fused Gradbridge run was " + (times[0] / times[2]).toFixed(1) +
    "× faster than direct MuJoCo-Warp on this workload.";
}

byId("workload").addEventListener("change", showTimes);
showTimes();
