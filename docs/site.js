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
  byId("next").textContent = step.disabled ? "—" : (k - 2 * gradient).toFixed(2);
  step.textContent = step.disabled ? "Target reached" : "Take one step";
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
  const [direct, bridge, fusedBridge, fusedDirect] = timings[byId("workload").selectedIndex];
  const values = [direct, bridge, fusedDirect, fusedBridge];
  document.querySelectorAll("#results td").forEach((cell, i) => {
    cell.textContent = (values[i] / 1000).toFixed(3);
  });
}

byId("workload").addEventListener("change", showTimes);
showTimes();
