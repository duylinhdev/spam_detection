const $ = (s) => document.querySelector(s);

function toast(message) {
  const el = $("#toast");
  el.textContent = message;
  el.classList.add("show");
  setTimeout(() => el.classList.remove("show"), 2600);
}

async function classify() {
  const text = $("#message").value.trim();
  if (!text) {
    toast("Vui lòng nhập nội dung tin nhắn");
    $("#message").focus();
    return;
  }
  $("#classify-btn").disabled = true;
  $("#classify-btn").textContent = "Đang phân tích...";
  try {
    const r = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    const d = await r.json();
    if (!d.ok) throw new Error(d.error);
    const result = $("#result");
    result.classList.add("show");
    $("#result-badge").className = "badge " + d.label;
    $("#result-badge").textContent =
      d.label === "spam" ? "THƯ RÁC" : "THƯ HỢP LỆ";
    $("#probability").textContent = d.spam_probability + "%";
    $("#prob-bar").style.width = d.spam_probability + "%";
    result.dataset.text = text;
    result.dataset.predicted = d.label;
  } catch (e) {
    toast(e instanceof Error ? e.message : "Không thể phân tích tin nhắn");
  } finally {
    $("#classify-btn").disabled = false;
    $("#classify-btn").textContent = "Phân tích tin nhắn";
  }
}

async function refreshFeedbackCount() {
  try {
    const r = await fetch("/api/feedback/count");
    const d = await r.json();
    $("#feedback-count").textContent = d.count ?? 0;
  } catch (e) {}
}

async function feedback(label) {
  const result = $("#result");
  const text = result.dataset.text;
  if (!text) {
    toast("Hãy phân tích tin nhắn trước");
    return;
  }
  const r = await fetch("/api/feedback", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, label, predicted: result.dataset.predicted }),
  });
  const d = await r.json();
  toast(d.message || d.error);
  refreshFeedbackCount();
}

$("#classify-btn").addEventListener("click", classify);
$("#message").addEventListener("keydown", (e) => {
  if (e.ctrlKey && e.key === "Enter") classify();
});
$("#spam-feedback").addEventListener("click", () => feedback("spam"));
$("#ham-feedback").addEventListener("click", () => feedback("ham"));
$("#clear-btn").addEventListener("click", () => {
  $("#message").value = "";
  $("#result").classList.remove("show");
});
$("#update-btn").addEventListener("click", async () => {
  $("#update-btn").disabled = true;
  $("#update-btn").textContent = "Đang cập nhật...";
  try {
    const r = await fetch("/api/update", { method: "POST" });
    const d = await r.json();
    toast(d.ok ? d.message : d.error);
    if (d.ok) {
      const status = `Cập nhật thành công: ${d.final_name}`;
      $("#update-status").textContent = status;
      localStorage.setItem("spam_model_update_status", status);
      refreshFeedbackCount();
    }
  } catch (e) {
    toast("Không thể cập nhật mô hình");
  } finally {
    $("#update-btn").disabled = false;
    $("#update-btn").textContent = "Cập nhật mô hình từ phản hồi";
  }
});
const savedUpdateStatus = localStorage.getItem("spam_model_update_status");
if (savedUpdateStatus) {
  $("#update-status").textContent = savedUpdateStatus;
}
refreshFeedbackCount();
