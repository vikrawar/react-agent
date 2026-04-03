(function () {
  /*
    Calls: POST /api/react
    Sends: { message: string }
    Expects: { answer: string, trace: array of step objects }
    On success: appends user + bot message bubbles to #chat-area
    On error: shows the error toast at bottom of screen
  */
  const chatArea  = document.getElementById("chat-area");
  const emptyState = document.getElementById("empty-state");
  const messageEl = document.getElementById("message");
  const submitBtn = document.getElementById("submit");
  const errorEl  = document.getElementById("error");
  const clearBtn  = document.getElementById("clear-btn");

  /*
    Calls: DELETE /api/history
    On success: wipes server-side conversation memory and resets the chat UI
  */
  clearBtn.addEventListener("click", async function () {
    await fetch("/api/history", { method: "DELETE" });
    // Remove all message bubbles, show empty state again
    Array.from(chatArea.querySelectorAll(".message")).forEach(function (el) { el.remove(); });
    if (emptyState) emptyState.style.display = "";
  });

  // Auto-resize the textarea as the user types
  messageEl.addEventListener("input", function () {
    this.style.height = "auto";
    this.style.height = Math.min(this.scrollHeight, 150) + "px";
  });

  // Enter = send, Shift+Enter = new line
  messageEl.addEventListener("keydown", function (e) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  });

  submitBtn.addEventListener("click", handleSend);

  function escapeHtml(s) {
    if (s == null) return "";
    return String(s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  function scrollToBottom() {
    chatArea.scrollTo({ top: chatArea.scrollHeight, behavior: "smooth" });
  }

  function setDisabled(yes) {
    submitBtn.disabled = yes;
    messageEl.disabled = yes;
  }

  function appendUserBubble(text) {
    if (emptyState) emptyState.style.display = "none";
    const el = document.createElement("div");
    el.className = "message user";
    el.innerHTML =
      "<div class='bubble'>" + escapeHtml(text) + "</div>" +
      "<div class='msg-avatar'>You</div>";
    chatArea.appendChild(el);
    scrollToBottom();
  }

  function appendTypingBubble() {
    const el = document.createElement("div");
    el.className = "message bot";
    el.innerHTML =
      "<div class='msg-avatar'>" +
        "<svg xmlns='http://www.w3.org/2000/svg' width='13' height='13' viewBox='0 0 24 24' fill='none'" +
        " stroke='currentColor' stroke-width='2.25' stroke-linecap='round' stroke-linejoin='round'>" +
        "<line x1='22' y1='2' x2='11' y2='13'/><polygon points='22 2 15 22 11 13 2 9 22 2'/></svg>" +
        "</div>" +
      "<div class='bubble'>" +
        "<div class='typing-indicator'>" +
          "<div class='typing-dot'></div>" +
          "<div class='typing-dot'></div>" +
          "<div class='typing-dot'></div>" +
        "</div>" +
      "</div>";
    chatArea.appendChild(el);
    scrollToBottom();
    return el;
  }

  /*
    Builds a collapsible reasoning timeline from the trace array.
    Model steps: show assistant_content (reasoning) + tool call cards.
    Tool steps:  show tool name, arguments, and the observation result.
  */
  function buildTraceHtml(trace) {
    if (!trace || !trace.length) return "";

    const stepsHtml = trace.map(function (row, idx) {
      const num = idx + 1;

      if (row.phase === "model") {
        const thinkingHtml = row.assistant_content
          ? "<div class='step-thinking'>" + escapeHtml(row.assistant_content) + "</div>"
          : "";

        let toolsHtml = "";
        if (row.tool_calls && row.tool_calls.length) {
          toolsHtml = row.tool_calls.map(function (tc) {
            // tc.arguments is a JSON string; pretty-print it
            let argsDisplay = tc.arguments || "";
            try { argsDisplay = JSON.stringify(JSON.parse(argsDisplay), null, 2); } catch (_) {}
            return (
              "<div class='tool-call-card'>" +
                "<div class='tool-call-name'>⚡ " + escapeHtml(tc.name || "") + "</div>" +
                "<pre class='step-code'>" + escapeHtml(argsDisplay) + "</pre>" +
              "</div>"
            );
          }).join("");
        } else {
          toolsHtml = "<p class='muted-note'>Final response — no further tool calls</p>";
        }

        return (
          "<li class='timeline-step phase-model'>" +
            "<div class='step-dot'>" + num + "</div>" +
            "<div class='step-content'>" +
              "<div class='step-header'>" +
                "<span class='step-badge'>model</span>" +
                "<span class='step-label'>step " + row.step + "</span>" +
              "</div>" +
              thinkingHtml +
              toolsHtml +
            "</div>" +
          "</li>"
        );
      }

      // Tool phase
      let argsDisplay = row.arguments || "";
      try { argsDisplay = JSON.stringify(JSON.parse(argsDisplay), null, 2); } catch (_) {}

      return (
        "<li class='timeline-step phase-tool'>" +
          "<div class='step-dot'>" + num + "</div>" +
          "<div class='step-content'>" +
            "<div class='step-header'>" +
              "<span class='step-badge'>tool</span>" +
              "<span class='step-label'>step " + row.step + " &nbsp;·&nbsp; " + escapeHtml(row.tool_name || "") + "</span>" +
            "</div>" +
            "<pre class='step-code'>" + escapeHtml(argsDisplay) + "</pre>" +
            "<pre class='step-code observation'>" + escapeHtml(row.observation || "") + "</pre>" +
          "</div>" +
        "</li>"
      );
    }).join("");

    const n = trace.length;
    return (
      "<div class='trace-section'>" +
        "<button class='trace-toggle' type='button'>" +
          "<span class='trace-chevron'>" +
            "<svg xmlns='http://www.w3.org/2000/svg' width='11' height='11' viewBox='0 0 24 24' fill='none'" +
            " stroke='currentColor' stroke-width='2.5' stroke-linecap='round' stroke-linejoin='round'>" +
            "<polyline points='9 18 15 12 9 6'/></svg>" +
          "</span>" +
          "Show reasoning (" + n + " step" + (n === 1 ? "" : "s") + ")" +
        "</button>" +
        "<ol class='trace-timeline' style='display:none'>" + stepsHtml + "</ol>" +
      "</div>"
    );
  }

  function replaceBotBubble(typingEl, answer, trace) {
    const bubble = typingEl.querySelector(".bubble");
    bubble.innerHTML =
      "<div class='answer-text'>" + escapeHtml(answer) + "</div>" +
      buildTraceHtml(trace);

    // Wire up the toggle button after inserting into DOM
    const toggle = bubble.querySelector(".trace-toggle");
    const timeline = bubble.querySelector(".trace-timeline");
    if (toggle && timeline) {
      toggle.addEventListener("click", function () {
        const open = this.classList.toggle("open");
        timeline.style.display = open ? "flex" : "none";
        this.childNodes[1].textContent =
          (open ? "Hide" : "Show") + " reasoning (" + trace.length +
          " step" + (trace.length === 1 ? "" : "s") + ")";
      });
    }
    scrollToBottom();
  }

  async function handleSend() {
    const message = messageEl.value.trim();
    if (!message || submitBtn.disabled) return;

    errorEl.textContent = "";
    messageEl.value = "";
    messageEl.style.height = "auto";
    setDisabled(true);

    appendUserBubble(message);
    const typingEl = appendTypingBubble();

    try {
      const res = await fetch("/api/react", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message }),
      });
      const data = await res.json().catch(function () { return {}; });
      if (!res.ok) {
        const detail = data.detail;
        const msg = typeof detail === "string"
          ? detail
          : (detail && JSON.stringify(detail)) || res.statusText;
        throw new Error(msg);
      }
      replaceBotBubble(typingEl, data.answer || "", data.trace || []);
    } catch (err) {
      typingEl.remove();
      errorEl.textContent = err.message || String(err);
      setTimeout(function () { errorEl.textContent = ""; }, 6000);
    } finally {
      setDisabled(false);
      messageEl.focus();
    }
  }
})();
