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
