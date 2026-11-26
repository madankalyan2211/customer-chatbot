(function () {
  "use strict";

  const STORAGE_KEYS = {
    chats: "tg_ai_chats_v2",
    settings: "tg_ai_settings_v2",
    collapsed: "tg_ai_sidebar_collapsed_v2",
  };

  const DEFAULT_SETTINGS = {
    maxResults: 6,
    showSources: true,
    showFollowups: true,
  };

  const FACET_FOLLOWUPS = {
    product_manual: [
      "How do I factory reset this device?",
      "What are its power or connectivity requirements?",
    ],
    troubleshooting_guide: [
      "What if the issue still persists after resetting?",
      "Is this hardware issue covered under warranty?",
    ],
    warranty_info: [
      "How do I file a warranty RMA claim?",
      "What does TechGear Care+ cover for this device?",
    ],
  };

  const appEl = document.getElementById("app");
  const mobileBackdrop = document.getElementById("mobile-backdrop");
  const sidebarCollapseBtn = document.getElementById("sidebar-collapse-btn");
  const sidebarOpenBtn = document.getElementById("sidebar-open-btn");
  const newChatBtn = document.getElementById("new-chat-btn");
  const headerNewChatBtn = document.getElementById("header-new-chat-btn");
  const historySearchInput = document.getElementById("history-search");
  const historyGroupsEl = document.getElementById("history-groups");
  const settingsBtn = document.getElementById("settings-btn");

  const chatHeaderEl = document.querySelector(".chat-header");
  const headerTitleEl = document.getElementById("header-title");
  const convStatusPill = document.getElementById("conv-status-pill");
  const humanSupportBtn = document.getElementById("human-support-btn");

  const chatViewportEl = document.getElementById("chat-viewport");
  const welcomeViewEl = document.getElementById("welcome-view");
  const threadViewEl = document.getElementById("thread-view");

  const composerForm = document.getElementById("composer-form");
  const composerInput = document.getElementById("composer-input");
  const sendBtn = document.getElementById("send-btn");
  const uploadBtn = document.getElementById("upload-btn");
  const uploadFileInput = document.getElementById("upload-file-input");

  const toastContainer = document.getElementById("toast-container");
  const modalBackdrop = document.getElementById("modal-backdrop");
  const modalPanel = document.getElementById("modal-panel");

  function loadJson(key, fallback) {
    try {
      const raw = localStorage.getItem(key);
      return raw ? JSON.parse(raw) : fallback;
    } catch (_) {
      return fallback;
    }
  }

  function saveJson(key, value) {
    try {
      localStorage.setItem(key, JSON.stringify(value));
    } catch (_) {
      // Ignore storage quota errors
    }
  }

  let chats = loadJson(STORAGE_KEYS.chats, []);
  if (!Array.isArray(chats)) chats = [];

  let settings = Object.assign({}, DEFAULT_SETTINGS, loadJson(STORAGE_KEYS.settings, {}));
  let sidebarCollapsed = Boolean(loadJson(STORAGE_KEYS.collapsed, false));
  let activeChatId = null;
  let pendingChatId = null;
  let historySearchQuery = "";

  function escapeHtml(text) {
    return String(text == null ? "" : text)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function showToast(message, variant = "default") {
    const toast = document.createElement("div");
    toast.className = `toast ${variant}`;
    toast.textContent = message;
    toastContainer.appendChild(toast);
    setTimeout(() => toast.remove(), 3000);
  }

  function closeModal() {
    modalBackdrop.classList.add("hidden");
    modalPanel.innerHTML = "";
  }

  function openModal(html, onBind) {
    modalPanel.innerHTML = html;
    modalBackdrop.classList.remove("hidden");
    if (typeof onBind === "function") onBind(modalPanel);
  }

  function formatInlineMarkdown(escaped) {
    return escaped
      .replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>')
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/\*([^*]+)\*/g, "<em>$1</em>");
  }

  function renderMarkdown(rawText) {
    const text = String(rawText == null ? "" : rawText).replace(/\r\n/g, "\n");
    const segments = text.split(/(```[\s\S]*?```)/g);

    return segments
      .map((seg) => {
        if (seg.startsWith("```") && seg.endsWith("```")) {
          const inner = seg.slice(3, -3);
          const nl = inner.indexOf("\n");
          const lang = nl > -1 ? inner.slice(0, nl).trim() : "";
          const code = nl > -1 ? inner.slice(nl + 1) : inner;
          return `
            <div class="code-card">
              <div class="code-card-head">
                <span>${escapeHtml(lang || "code")}</span>
                <button class="code-copy-btn" type="button">Copy</button>
              </div>
              <pre><code>${escapeHtml(code)}</code></pre>
            </div>
          `;
        }

        const lines = seg.split("\n");
        let html = "";
        let inUl = false;
        let inOl = false;

        const closeLists = () => {
          if (inUl) {
            html += "</ul>";
            inUl = false;
          }
          if (inOl) {
            html += "</ol>";
            inOl = false;
          }
        };

        lines.forEach((line) => {
          const trimmed = line.trim();
          if (!trimmed) {
            closeLists();
            return;
          }

          const hMatch = trimmed.match(/^(#{1,3})\s+(.+)$/);
          if (hMatch) {
            closeLists();
            const level = hMatch[1].length;
            html += `<h${level}>${formatInlineMarkdown(escapeHtml(hMatch[2]))}</h${level}>`;
            return;
          }

          const ulMatch = trimmed.match(/^[-*]\s+(.+)$/);
          if (ulMatch) {
            if (inOl) {
              html += "</ol>";
              inOl = false;
            }
            if (!inUl) {
              html += "<ul>";
              inUl = true;
            }
            html += `<li>${formatInlineMarkdown(escapeHtml(ulMatch[1]))}</li>`;
            return;
          }

          const olMatch = trimmed.match(/^\d+\.\s+(.+)$/);
          if (olMatch) {
            if (inUl) {
              html += "</ul>";
              inUl = false;
            }
            if (!inOl) {
              html += "<ol>";
              inOl = true;
            }
            html += `<li>${formatInlineMarkdown(escapeHtml(olMatch[1]))}</li>`;
            return;
          }

          closeLists();
          html += `<p>${formatInlineMarkdown(escapeHtml(trimmed))}</p>`;
        });

        closeLists();
        return html;
      })
      .join("");
  }

  function formatTime(iso) {
    if (!iso) return "";
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return "";
    return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  }

  function getDateBucket(iso) {
    const d = new Date(iso || Date.now());
    const now = new Date();
    const startToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
    const startMsg = new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime();
    const diffDays = Math.round((startToday - startMsg) / 86400000);
    if (diffDays <= 0) return "Today";
    if (diffDays === 1) return "Yesterday";
    if (diffDays <= 7) return "Previous 7 Days";
    return "Earlier";
  }

  function getActiveChat() {
    return chats.find((c) => c.id === activeChatId) || null;
  }

  function closeMobileSidebar() {
    appEl.classList.remove("mobile-sidebar-open");
    mobileBackdrop.classList.add("hidden");
  }

  function autoResizeComposer() {
    composerInput.style.height = "auto";
    composerInput.style.height = Math.min(composerInput.scrollHeight, 180) + "px";
  }

  function updateSendButton() {
    sendBtn.disabled = !composerInput.value.trim() || pendingChatId !== null;
  }

  function scrollToBottom() {
    chatViewportEl.scrollTo({ top: chatViewportEl.scrollHeight, behavior: "smooth" });
  }

  function buildFollowupsForMessage(msg, userQuestion) {
    if (!settings.showFollowups || msg.isError) return [];
    const suggestions = [];
    const docTypes = new Set((msg.citations || []).map((c) => c.doc_type));

    docTypes.forEach((dt) => {
      (FACET_FOLLOWUPS[dt] || []).forEach((q) => {
        if (q.toLowerCase() !== String(userQuestion || "").toLowerCase() && !suggestions.includes(q)) {
          suggestions.push(q);
        }
      });
    });

    if (suggestions.length === 0) {
      suggestions.push(
        "How do I reset the AirMesh AX3000 router?",
        "What is the warranty for NovaBook 14 Pro?"
      );
    }
    return suggestions.slice(0, 3);
  }

  function renderSidebar() {
    appEl.classList.toggle("sidebar-collapsed", sidebarCollapsed);

    const q = historySearchQuery.trim().toLowerCase();
    const filtered = chats.filter((c) => {
      if (!q) return true;
      return (
        c.title.toLowerCase().includes(q) ||
        c.messages.some((m) => m.content.toLowerCase().includes(q))
      );
    });

    if (filtered.length === 0) {
      historyGroupsEl.innerHTML = `<div class="history-empty">${
        q ? "No conversations match your search." : "Your recent support conversations will appear here."
      }</div>`;
      return;
    }

    const order = ["Today", "Yesterday", "Previous 7 Days", "Earlier"];
    const grouped = { Today: [], Yesterday: [], "Previous 7 Days": [], Earlier: [] };
    filtered.forEach((c) => {
      const bucket = getDateBucket(c.updatedAt || c.createdAt);
      grouped[bucket].push(c);
    });

    historyGroupsEl.innerHTML = order
      .filter((label) => grouped[label].length > 0)
      .map(
        (label) => `
          <div>
            <div class="history-group-label">${label}</div>
            ${grouped[label]
              .map(
                (chat) => `
                  <div class="history-item ${chat.id === activeChatId ? "active" : ""}" data-chat-id="${escapeHtml(chat.id)}">
                    <span class="history-item-title">${escapeHtml(chat.title)}</span>
                    <button class="history-item-delete" type="button" data-delete-chat="${escapeHtml(chat.id)}" title="Delete conversation" aria-label="Delete conversation">
                      <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round">
                        <path d="M18 6 6 18M6 6l12 12"/>
                      </svg>
                    </button>
                  </div>
                `
              )
              .join("")}
          </div>
        `
      )
      .join("");
  }

  function renderHeader(chat) {
    chatHeaderEl.classList.toggle("has-thread", Boolean(chat));
    if (!chat) {
      headerTitleEl.textContent = "New conversation";
      convStatusPill.classList.add("hidden");
      return;
    }

    headerTitleEl.textContent = chat.title;
    convStatusPill.classList.remove("hidden");
    const status = chat.status || "active";
    convStatusPill.className = `status-pill ${status === "resolved" ? "resolved" : status === "human" ? "human" : ""}`;
    convStatusPill.textContent =
      status === "resolved" ? "Resolved" : status === "human" ? "Human Requested" : "Active";
    convStatusPill.title = "Click to toggle Resolved / Active";
  }

  function renderThread() {
    const chat = getActiveChat();
    renderHeader(chat);

    if (!chat) {
      welcomeViewEl.classList.remove("hidden");
      threadViewEl.classList.add("hidden");
      threadViewEl.innerHTML = "";
      return;
    }

    welcomeViewEl.classList.add("hidden");
    threadViewEl.classList.remove("hidden");

    const lastAssistantIdx = chat.messages.reduce(
      (acc, m, idx) => (m.role === "assistant" ? idx : acc),
      -1
    );

    const blocksHtml = chat.messages
      .map((msg, idx) => {
        if (msg.role === "user") {
          return `
            <div class="message-block user">
              <div class="user-bubble">${escapeHtml(msg.content)}</div>
              <span class="msg-time">${formatTime(msg.timestamp)}</span>
            </div>
          `;
        }

        if (msg.isError) {
          return `
            <div class="message-block assistant">
              <div class="assistant-wrap">
                <span class="assistant-badge" aria-hidden="true">AI</span>
                <div class="assistant-body">
                  <div class="error-card">
                    <span>${escapeHtml(msg.content)}</span>
                    <button class="btn-soft" type="button" data-retry-idx="${idx}">Retry</button>
                  </div>
                </div>
              </div>
            </div>
          `;
        }

        const sourcesHtml =
          settings.showSources && Array.isArray(msg.sources) && msg.sources.length
            ? `
              <div class="sources-row">
                ${msg.sources.map((src) => `<span class="source-pill">Source: ${escapeHtml(src)}</span>`).join("")}
              </div>
            `
            : "";

        const lowConfidenceBox =
          typeof msg.confidence === "number" && msg.confidence < 0.15
            ? `
              <div class="support-hint-box">
                <span>Need help from a specialist with this question?</span>
                <button class="btn-soft" type="button" data-action="open-human-handoff">Request Human Agent</button>
              </div>
            `
            : "";

        const prevUser = idx > 0 && chat.messages[idx - 1].role === "user" ? chat.messages[idx - 1].content : "";
        const followups = idx === lastAssistantIdx && pendingChatId !== chat.id
          ? buildFollowupsForMessage(msg, prevUser)
          : [];

        const followupsHtml = followups.length
          ? `
            <div class="followups-row">
              ${followups.map((q) => `<button class="followup-chip" type="button" data-followup="${escapeHtml(q)}">${escapeHtml(q)}</button>`).join("")}
            </div>
          `
          : "";

        return `
          <div class="message-block assistant">
            <div class="assistant-wrap">
              <span class="assistant-badge" aria-hidden="true">
                <svg width="15" height="15" viewBox="0 0 24 24" fill="none">
                  <path d="M7.5 10.25C7.5 9.01 8.51 8 9.75 8H14.25C15.49 8 16.5 9.01 16.5 10.25V12.75C16.5 13.99 15.49 15 14.25 15H11.4L8.6 17V15C7.98 14.78 7.5 13.85 7.5 12.75V10.25Z" fill="#4F46E5"/>
                </svg>
              </span>
              <div class="assistant-body">
                ${msg.isStreaming && !msg.content
                  ? `<div class="typing-wrap" aria-label="AI is generating a response"><div class="typing-dots"><span></span><span></span><span></span></div><div class="skeleton-line" style="width:76%;"></div></div>`
                  : `<div class="markdown">${renderMarkdown(msg.content)}</div>`}
                ${sourcesHtml}
                ${lowConfidenceBox}

                <div class="msg-footer">
                  <div class="msg-actions">
                    <button class="msg-action-btn" type="button" data-copy-msg="${escapeHtml(msg.id)}" title="Copy response">
                      Copy
                    </button>
                    ${prevUser ? `
                      <button class="msg-action-btn" type="button" data-regen-idx="${idx}" title="Regenerate response">
                        Regenerate
                      </button>
                    ` : ""}
                    <button class="msg-action-btn ${msg.feedback === "up" ? "active" : ""}" type="button" data-feedback="up" data-msg-id="${escapeHtml(msg.id)}" title="Helpful">
                      👍
                    </button>
                    <button class="msg-action-btn ${msg.feedback === "down" ? "active" : ""}" type="button" data-feedback="down" data-msg-id="${escapeHtml(msg.id)}" title="Not helpful">
                      👎
                    </button>
                  </div>
                  <span class="msg-time">${msg.llmProvider ? `${escapeHtml(msg.llmProvider)} · ` : ""}${formatTime(msg.timestamp)}</span>
                </div>

                ${followupsHtml}
              </div>
            </div>
          </div>
        `;
      })
      .join("");

    const typingHtml =
      pendingChatId === chat.id && !chat.messages.some((m) => m.isStreaming)
        ? `
          <div class="message-block assistant">
            <div class="assistant-wrap">
              <span class="assistant-badge" aria-hidden="true">AI</span>
              <div class="typing-wrap" aria-label="AI is generating a response">
                <div class="typing-dots"><span></span><span></span><span></span></div>
                <div class="skeleton-line" style="width:88%;"></div>
                <div class="skeleton-line" style="width:64%;"></div>
              </div>
            </div>
          </div>
        `
        : "";

    threadViewEl.innerHTML = blocksHtml + typingHtml;
  }

  function renderAll() {
    renderSidebar();
    renderThread();
    updateSendButton();
  }

  function startNewChat() {
    activeChatId = null;
    closeMobileSidebar();
    renderAll();
    composerInput.focus();
  }

  async function queryBackendStreaming(promptText, history, onRetrieval, onToken, onDone) {
    const payloadBody = JSON.stringify({
      query: promptText,
      max_results: Number(settings.maxResults || 6),
      history: history || [],
    });

    const res = await fetch("/query/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: payloadBody,
    });

    if (res.status === 404) {
      const fallbackRes = await fetch("/query", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: payloadBody,
      });
      const data = await fallbackRes.json();
      if (!fallbackRes.ok) throw new Error(data.detail || `HTTP ${fallbackRes.status}`);
      onRetrieval(data);
      onToken(data.answer || "");
      onDone(data);
      return;
    }

    if (!res.ok || !res.body) {
      let detail = `HTTP ${res.status}`;
      try {
        const err = await res.json();
        detail = err.detail || detail;
      } catch (_) {}
      throw new Error(detail);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    const dispatchBlock = (block) => {
      const lines = block.split("\n");
      let eventName = "message";
      const dataParts = [];
      lines.forEach((line) => {
        if (line.startsWith("event:")) eventName = line.slice(6).trim();
        else if (line.startsWith("data:")) dataParts.push(line.slice(5).trimStart());
      });
      if (!dataParts.length) return;
      const payload = JSON.parse(dataParts.join("\n"));
      if (eventName === "retrieval") onRetrieval(payload);
      else if (eventName === "token") onToken(payload.token || "");
      else if (eventName === "done") onDone(payload);
      else if (eventName === "error") throw new Error(payload.detail || "Streaming error");
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const blocks = buffer.split("\n\n");
      buffer = blocks.pop() || "";
      blocks.forEach(dispatchBlock);
    }
    if (buffer.trim()) dispatchBlock(buffer);
  }

  async function sendMessage(rawText) {
    const text = rawText.trim();
    if (!text || pendingChatId !== null) return;

    let chat = getActiveChat();
    if (!chat) {
      chat = {
        id: "chat-" + Date.now(),
        title: text.length > 44 ? text.slice(0, 44) + "..." : text,
        status: "active",
        createdAt: new Date().toISOString(),
        updatedAt: new Date().toISOString(),
        messages: [],
      };
      chats.unshift(chat);
      activeChatId = chat.id;
    }

    chat.messages.push({
      id: "m-" + Date.now(),
      role: "user",
      content: text,
      timestamp: new Date().toISOString(),
    });
    chat.updatedAt = new Date().toISOString();
    if (chat.status === "resolved") chat.status = "active";

    composerInput.value = "";
    autoResizeComposer();
    pendingChatId = chat.id;
    saveJson(STORAGE_KEYS.chats, chats);
    renderAll();
    scrollToBottom();

    const botMsg = {
      id: "m-" + (Date.now() + 1),
      role: "assistant",
      content: "",
      sources: [],
      citations: [],
      confidence: null,
      feedback: null,
      isStreaming: true,
      timestamp: new Date().toISOString(),
    };

    const priorHistory = chat.messages
      .slice(0, -1)
      .filter((m) => !m.isError && m.content)
      .slice(-6)
      .map((m) => ({ role: m.role, content: m.content }));

    try {
      await queryBackendStreaming(
        text,
        priorHistory,
        (meta) => {
          botMsg.sources = Array.isArray(meta.sources) ? meta.sources : [];
          botMsg.citations = Array.isArray(meta.citations) ? meta.citations : [];
          botMsg.confidence = typeof meta.confidence === "number" ? meta.confidence : null;
          if (!chat.messages.includes(botMsg)) chat.messages.push(botMsg);
          renderThread();
        },
        (tok) => {
          if (!chat.messages.includes(botMsg)) chat.messages.push(botMsg);
          botMsg.content += tok;
          renderThread();
          chatViewportEl.scrollTop = chatViewportEl.scrollHeight;
        },
        (doneMeta) => {
          botMsg.isStreaming = false;
          if (doneMeta && doneMeta.llm_provider) botMsg.llmProvider = doneMeta.llm_provider;
          if (doneMeta && Array.isArray(doneMeta.sources)) botMsg.sources = doneMeta.sources;
          if (doneMeta && Array.isArray(doneMeta.citations)) botMsg.citations = doneMeta.citations;
          if (doneMeta && typeof doneMeta.confidence === "number") botMsg.confidence = doneMeta.confidence;
        }
      );
      if (!botMsg.content.trim()) {
        botMsg.content = "No response returned.";
      }
      botMsg.isStreaming = false;
    } catch (err) {
      const idx = chat.messages.indexOf(botMsg);
      if (idx !== -1) chat.messages.splice(idx, 1);
      chat.messages.push({
        id: "m-" + (Date.now() + 2),
        role: "assistant",
        content: `Unable to reach AI service: ${err.message}`,
        isError: true,
        timestamp: new Date().toISOString(),
      });
      showToast("Failed to reach support AI", "default");
    } finally {
      pendingChatId = null;
      chat.updatedAt = new Date().toISOString();
      saveJson(STORAGE_KEYS.chats, chats);
      renderAll();
      scrollToBottom();
      composerInput.focus();
    }
  }

  async function regenerateAt(assistantIndex) {
    const chat = getActiveChat();
    if (!chat || pendingChatId !== null) return;
    const prevUser = assistantIndex > 0 ? chat.messages[assistantIndex - 1] : null;
    if (!prevUser || prevUser.role !== "user") return;

    chat.messages.splice(assistantIndex, 1);
    pendingChatId = chat.id;
    renderAll();
    scrollToBottom();

    const botMsg = {
      id: "m-" + Date.now(),
      role: "assistant",
      content: "",
      sources: [],
      citations: [],
      confidence: null,
      feedback: null,
      isStreaming: true,
      timestamp: new Date().toISOString(),
    };

    const priorHistory = chat.messages
      .slice(0, assistantIndex)
      .filter((m) => !m.isError && m.content)
      .slice(-6)
      .map((m) => ({ role: m.role, content: m.content }));

    try {
      await queryBackendStreaming(
        prevUser.content,
        priorHistory,
        (meta) => {
          botMsg.sources = Array.isArray(meta.sources) ? meta.sources : [];
          botMsg.citations = Array.isArray(meta.citations) ? meta.citations : [];
          botMsg.confidence = typeof meta.confidence === "number" ? meta.confidence : null;
          chat.messages.splice(assistantIndex, 0, botMsg);
          renderThread();
        },
        (tok) => {
          if (!chat.messages.includes(botMsg)) chat.messages.splice(assistantIndex, 0, botMsg);
          botMsg.content += tok;
          renderThread();
          chatViewportEl.scrollTop = chatViewportEl.scrollHeight;
        },
        (doneMeta) => {
          botMsg.isStreaming = false;
          if (doneMeta && doneMeta.llm_provider) botMsg.llmProvider = doneMeta.llm_provider;
        }
      );
      botMsg.isStreaming = false;
      showToast("Response regenerated", "success");
    } catch (err) {
      const idx = chat.messages.indexOf(botMsg);
      if (idx !== -1) chat.messages.splice(idx, 1);
      chat.messages.splice(assistantIndex, 0, {
        id: "m-" + Date.now(),
        role: "assistant",
        content: `Unable to regenerate response: ${err.message}`,
        isError: true,
        timestamp: new Date().toISOString(),
      });
    } finally {
      pendingChatId = null;
      saveJson(STORAGE_KEYS.chats, chats);
      renderAll();
      scrollToBottom();
    }
  }

  function openHumanHandoffModal() {
    const chat = getActiveChat();
    const summaryText = chat && chat.messages.length
      ? chat.messages
          .map((m) => `${m.role === "user" ? "Customer" : "TechGear AI"}: ${m.content}`)
          .join("\n\n")
      : "No chat messages yet — requesting direct assistance with a TechGear device.";

    openModal(
      `
        <div class="modal-head">
          <h2>Talk to Customer Support</h2>
          <button id="modal-close-btn" class="icon-btn" type="button" aria-label="Close">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M18 6 6 18M6 6l12 12"/></svg>
          </button>
        </div>
        <p style="margin:0 0 10px;font-size:13px;color:var(--text-secondary);">
          Reach a TechGear specialist via <strong>support.techgear.example.com/warranty</strong> or call <strong>1-800-555-0199</strong>. Copy your conversation summary below for faster RMA or technical assistance.
        </p>
        <div class="summary-box">${escapeHtml(summaryText)}</div>
        <div style="display:flex;justify-content:flex-end;gap:8px;margin-top:12px;">
          <button id="handoff-copy-btn" class="btn-soft" type="button">Copy Summary</button>
          ${chat ? `<button id="handoff-mark-btn" class="btn-soft" style="background:var(--accent);color:#fff;border-color:transparent;" type="button">Mark Human Requested</button>` : ""}
        </div>
      `,
      (panel) => {
        panel.querySelector("#modal-close-btn").addEventListener("click", closeModal);
        panel.querySelector("#handoff-copy-btn").addEventListener("click", () => {
          if (navigator.clipboard) {
            navigator.clipboard.writeText(summaryText);
            showToast("Conversation summary copied", "success");
          }
        });
        const markBtn = panel.querySelector("#handoff-mark-btn");
        if (markBtn && chat) {
          markBtn.addEventListener("click", () => {
            chat.status = "human";
            saveJson(STORAGE_KEYS.chats, chats);
            closeModal();
            renderAll();
            showToast("Marked as Human Requested", "success");
          });
        }
      }
    );
  }

  function openSettingsModal() {
    openModal(
      `
        <div class="modal-head">
          <h2>Settings</h2>
          <button id="modal-close-btn" class="icon-btn" type="button" aria-label="Close">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M18 6 6 18M6 6l12 12"/></svg>
          </button>
        </div>

        <div class="setting-row">
          <div>
            <div class="setting-title">Retrieved Context Chunks</div>
            <div class="setting-desc">Number of knowledge excerpts per query (max_results)</div>
          </div>
          <select id="set-max-results" class="select">
            ${[2, 4, 6, 8].map((n) => `<option value="${n}" ${Number(settings.maxResults) === n ? "selected" : ""}>${n}</option>`).join("")}
          </select>
        </div>

        <div class="setting-row">
          <div>
            <div class="setting-title">Show Source Citations</div>
            <div class="setting-desc">Display cited documents below AI answers</div>
          </div>
          <input id="set-show-sources" type="checkbox" ${settings.showSources ? "checked" : ""} />
        </div>

        <div class="setting-row">
          <div>
            <div class="setting-title">Suggested Follow-up Questions</div>
            <div class="setting-desc">Show clickable next-step prompts after responses</div>
          </div>
          <input id="set-show-followups" type="checkbox" ${settings.showFollowups ? "checked" : ""} />
        </div>

        <div class="setting-row">
          <div>
            <div class="setting-title">Knowledge Base Status</div>
            <div id="set-health-info" class="setting-desc">Checking backend...</div>
          </div>
          <button id="set-reindex-btn" class="btn-soft" type="button">Re-index KB</button>
        </div>

        <div class="setting-row">
          <div>
            <div class="setting-title">Clear Conversations</div>
            <div class="setting-desc">Remove saved chat history from this browser</div>
          </div>
          <button id="set-clear-btn" class="btn-danger-soft" type="button">Clear All</button>
        </div>
      `,
      (panel) => {
        panel.querySelector("#modal-close-btn").addEventListener("click", closeModal);

        panel.querySelector("#set-max-results").addEventListener("change", (e) => {
          settings.maxResults = Number(e.target.value);
          saveJson(STORAGE_KEYS.settings, settings);
          showToast(`Context chunks set to ${settings.maxResults}`);
        });

        panel.querySelector("#set-show-sources").addEventListener("change", (e) => {
          settings.showSources = e.target.checked;
          saveJson(STORAGE_KEYS.settings, settings);
          renderThread();
        });

        panel.querySelector("#set-show-followups").addEventListener("change", (e) => {
          settings.showFollowups = e.target.checked;
          saveJson(STORAGE_KEYS.settings, settings);
          renderThread();
        });

        const healthInfo = panel.querySelector("#set-health-info");
        const loadHealth = async () => {
          try {
            const res = await fetch("/health");
            if (!res.ok) throw new Error(`HTTP ${res.status}`);
            const h = await res.json();
            const errSuffix = h.last_llm_error ? ` · Err: ${h.last_llm_error}` : "";
            healthInfo.textContent = `Online · ${h.indexed_chunks} chunks · ${h.vector_backend} · ${h.active_llm || h.llm_provider}${errSuffix}`;
          } catch (err) {
            healthInfo.textContent = `Offline (${err.message})`;
          }
        };
        loadHealth();

        const reindexBtn = panel.querySelector("#set-reindex-btn");
        reindexBtn.addEventListener("click", async () => {
          reindexBtn.disabled = true;
          reindexBtn.textContent = "Indexing...";
          try {
            const res = await fetch("/ingest", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({}),
            });
            if (!res.ok) throw new Error(`HTTP ${res.status}`);
            await loadHealth();
            showToast("Knowledge base re-indexed", "success");
          } catch (err) {
            showToast(`Re-index failed: ${err.message}`);
          } finally {
            reindexBtn.disabled = false;
            reindexBtn.textContent = "Re-index KB";
          }
        });

        panel.querySelector("#set-clear-btn").addEventListener("click", () => {
          chats = [];
          activeChatId = null;
          saveJson(STORAGE_KEYS.chats, chats);
          closeModal();
          renderAll();
          showToast("Conversation history cleared");
        });
      }
    );
  }

  // Composer listeners
  composerInput.addEventListener("input", () => {
    autoResizeComposer();
    updateSendButton();
  });

  composerInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (!sendBtn.disabled) composerForm.requestSubmit();
    }
  });

  composerForm.addEventListener("submit", (e) => {
    e.preventDefault();
    sendMessage(composerInput.value);
  });

  uploadBtn.addEventListener("click", () => {
    uploadFileInput.click();
  });

  uploadFileInput.addEventListener("change", async () => {
    const file = uploadFileInput.files && uploadFileInput.files[0];
    if (!file) return;

    uploadBtn.disabled = true;
    try {
      const isBinary = file.name.toLowerCase().endsWith(".pdf");
      const content = await new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onerror = () => reject(new Error("Could not read file"));
        if (isBinary) {
          reader.onload = () => {
            const result = String(reader.result || "");
            resolve(result.includes(",") ? result.split(",")[1] : result);
          };
          reader.readAsDataURL(file);
        } else {
          reader.onload = () => resolve(String(reader.result || ""));
          reader.readAsText(file);
        }
      });

      const res = await fetch("/upload", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          filename: file.name,
          content,
          is_base64: isBinary,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      showToast(`Indexed ${data.filename} (+${data.chunks_added} chunks live)`, "success");
    } catch (err) {
      showToast(`Upload failed: ${err.message}`);
    } finally {
      uploadFileInput.value = "";
      uploadBtn.disabled = false;
    }
  });

  // Welcome cards
  document.querySelectorAll(".suggestion-card").forEach((card) => {
    card.addEventListener("click", () => {
      if (card.dataset.action === "human-handoff") {
        openHumanHandoffModal();
        return;
      }
      if (card.dataset.prompt) {
        sendMessage(card.dataset.prompt);
      }
    });
  });

  // Thread event delegation
  threadViewEl.addEventListener("click", (e) => {
    const copyCodeBtn = e.target.closest(".code-copy-btn");
    if (copyCodeBtn) {
      const code = copyCodeBtn.closest(".code-card").querySelector("code");
      if (code && navigator.clipboard) {
        navigator.clipboard.writeText(code.textContent || "");
        showToast("Code copied", "success");
      }
      return;
    }

    const copyMsgBtn = e.target.closest("[data-copy-msg]");
    if (copyMsgBtn) {
      const chat = getActiveChat();
      const msg = chat && chat.messages.find((m) => m.id === copyMsgBtn.dataset.copyMsg);
      if (msg && navigator.clipboard) {
        navigator.clipboard.writeText(msg.content);
        showToast("Response copied", "success");
      }
      return;
    }

    const regenBtn = e.target.closest("[data-regen-idx]");
    if (regenBtn) {
      regenerateAt(Number(regenBtn.dataset.regenIdx));
      return;
    }

    const retryBtn = e.target.closest("[data-retry-idx]");
    if (retryBtn) {
      regenerateAt(Number(retryBtn.dataset.retryIdx));
      return;
    }

    const fbBtn = e.target.closest("[data-feedback]");
    if (fbBtn) {
      const chat = getActiveChat();
      const msg = chat && chat.messages.find((m) => m.id === fbBtn.dataset.msgId);
      if (msg) {
        msg.feedback = msg.feedback === fbBtn.dataset.feedback ? null : fbBtn.dataset.feedback;
        saveJson(STORAGE_KEYS.chats, chats);
        renderThread();
        showToast("Feedback recorded", "success");
      }
      return;
    }

    const followupBtn = e.target.closest("[data-followup]");
    if (followupBtn) {
      sendMessage(followupBtn.dataset.followup);
      return;
    }

    if (e.target.closest('[data-action="open-human-handoff"]')) {
      openHumanHandoffModal();
    }
  });

  // Sidebar & Header listeners
  newChatBtn.addEventListener("click", startNewChat);
  headerNewChatBtn.addEventListener("click", startNewChat);
  humanSupportBtn.addEventListener("click", openHumanHandoffModal);
  settingsBtn.addEventListener("click", openSettingsModal);

  convStatusPill.addEventListener("click", () => {
    const chat = getActiveChat();
    if (!chat) return;
    chat.status = chat.status === "resolved" ? "active" : "resolved";
    saveJson(STORAGE_KEYS.chats, chats);
    renderHeader(chat);
    showToast(chat.status === "resolved" ? "Marked as Resolved" : "Reopened conversation", "success");
  });

  historySearchInput.addEventListener("input", (e) => {
    historySearchQuery = e.target.value;
    renderSidebar();
  });

  historyGroupsEl.addEventListener("click", (e) => {
    const delBtn = e.target.closest("[data-delete-chat]");
    if (delBtn) {
      e.stopPropagation();
      const id = delBtn.dataset.deleteChat;
      chats = chats.filter((c) => c.id !== id);
      if (activeChatId === id) activeChatId = null;
      saveJson(STORAGE_KEYS.chats, chats);
      renderAll();
      showToast("Conversation deleted");
      return;
    }

    const item = e.target.closest("[data-chat-id]");
    if (item) {
      activeChatId = item.dataset.chatId;
      closeMobileSidebar();
      renderAll();
      scrollToBottom();
    }
  });

  sidebarCollapseBtn.addEventListener("click", () => {
    if (window.innerWidth <= 820) {
      closeMobileSidebar();
      return;
    }
    sidebarCollapsed = !sidebarCollapsed;
    saveJson(STORAGE_KEYS.collapsed, sidebarCollapsed);
    renderSidebar();
  });

  sidebarOpenBtn.addEventListener("click", () => {
    if (window.innerWidth <= 820) {
      appEl.classList.add("mobile-sidebar-open");
      mobileBackdrop.classList.remove("hidden");
      return;
    }
    sidebarCollapsed = false;
    saveJson(STORAGE_KEYS.collapsed, false);
    renderSidebar();
  });

  mobileBackdrop.addEventListener("click", closeMobileSidebar);
  modalBackdrop.addEventListener("click", (e) => {
    if (e.target === modalBackdrop) closeModal();
  });

  renderAll();
  composerInput.focus();
})();
