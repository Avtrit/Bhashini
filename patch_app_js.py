import re
import os

with open(os.path.join("static", "app.js"), "r", encoding="utf-8") as f:
    js_code = f.read()

# 1. Replace submitMessage
new_submit_message = """    async function submitMessage(messageText) {
        userInput.value = "";
        userInput.style.height = "auto";
        welcomeContainer.style.display = "none";

        appendMessage("user", messageText);
        chatHistory.push({ role: "user", content: messageText });

        showLoader(true);
        let assistantBubble = appendMessage("assistant", "<span class='streaming-cursor'></span>", []);
        let assistantTextContainer = assistantBubble.querySelector('.message-text');
        
        let fullAnswer = "";

        try {
            const payload = {
                message: messageText,
                history: chatHistory.slice(-10),
                provider: providerSelect.value,
                model: modelInput.value.trim() || null,
                k: parseInt(kSlider.value),
                temperature: parseFloat(tempSlider.value)
            };

            showLoader(false); // hide main loader since we are streaming now

            const response = await fetch("/api/chat", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload)
            });

            if (!response.ok) {
                const errData = await response.json().catch(() => ({}));
                throw new Error(errData.detail || "Server error occurred");
            }

            const reader = response.body.getReader();
            const decoder = new TextDecoder("utf-8");

            while (true) {
                const { done, value } = await reader.read();
                if (done) break;

                const chunkText = decoder.decode(value, { stream: true });
                const lines = chunkText.split("\\n");
                
                for (const line of lines) {
                    if (line.startsWith("data: ")) {
                        const jsonStr = line.replace("data: ", "");
                        try {
                            const data = JSON.parse(jsonStr);
                            if (data.error) {
                                throw new Error(data.error);
                            }
                            if (data.sources) {
                                renderSources(assistantBubble, data.sources);
                            }
                            if (data.chunk !== undefined) {
                                fullAnswer += data.chunk;
                                assistantTextContainer.innerHTML = parseMarkdown(fullAnswer) + "<span class='streaming-cursor'></span>";
                                scrollToBottom();
                            }
                            if (data.answer !== undefined) {
                                // Fast path exact match
                                fullAnswer = data.answer;
                                assistantTextContainer.innerHTML = parseMarkdown(fullAnswer);
                                scrollToBottom();
                            }
                        } catch (e) {
                            console.error("Error parsing SSE data:", e);
                        }
                    }
                }
            }

            // Remove cursor at end
            assistantTextContainer.innerHTML = parseMarkdown(fullAnswer);
            chatHistory.push({ role: "assistant", content: fullAnswer });

        } catch (err) {
            console.error("Chat Error:", err);
            assistantBubble.remove();
            appendError(err.message || "Failed to contact the chatbot server.");
            showLoader(false);
        }
    }

    function renderSources(bubble, sources) {
        if (!sources || sources.length === 0) return;
        const accordionId = `accordion-${Date.now()}`;
        let contentHtml = `
            <div class="sources-card" id="${accordionId}">
                <div class="sources-header" onclick="document.getElementById('${accordionId}').classList.toggle('open')">
                    <span class="sources-title">
                        <i class="fa-solid fa-receipt"></i> Retrieved Sources (${sources.length} chunks used)
                    </span>
                    <i class="fa-solid fa-chevron-down sources-icon"></i>
                </div>
                <div class="sources-content" style="display: none;">
        `;
        sources.forEach(src => {
            contentHtml += `
                <div class="source-item">
                    <div class="source-meta">
                        <span class="source-topic"><i class="fa-solid fa-folder-open"></i> ${escapeHtml(src.topic)}</span>
                        <span class="source-pages"><i class="fa-solid fa-file-lines"></i> ${escapeHtml(src.source)}</span>
                    </div>
                    <div class="source-snippet">${escapeHtml(src.content)}</div>
                </div>
            `;
        });
        contentHtml += `</div></div>`;
        
        let msgContent = bubble.querySelector('.message-content');
        msgContent.insertAdjacentHTML('beforeend', contentHtml);
        
        // Add click listener to newly injected source header manually
        const header = bubble.querySelector('.sources-header');
        const content = bubble.querySelector('.sources-content');
        header.onclick = function() {
            const card = document.getElementById(accordionId);
            card.classList.toggle('open');
            content.style.display = card.classList.contains('open') ? 'block' : 'none';
            if (card.classList.contains('open')) {
                const icon = header.querySelector('.sources-icon');
                icon.style.transform = 'rotate(180deg)';
            } else {
                const headerIcon = header.querySelector('.sources-icon');
                headerIcon.style.transform = 'none';
            }
        };
    }
"""

js_code = re.sub(r'async function submitMessage\(messageText\) \{.*?\}(?=\s*// Loader visibility toggler)', new_submit_message, js_code, flags=re.DOTALL)


# 2. Replace appendMessage to return bubble instead of sources logic inline
new_append_message = """    function appendMessage(role, text, sources = []) {
        const bubble = document.createElement("div");
        bubble.className = `message-bubble ${role}-message`;
        
        const timestamp = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
        const avatarIcon = role === "user" ? '<i class="fa-solid fa-user"></i>' : '<img src="/static/avtrit_avatar.png" style="width: 28px; height: 28px; border-radius: 4px; object-fit: cover;">';
        const senderName = role === "user" ? "You" : "Avtrit API Chatbot";
        
        let contentHtml = `
            <div class="avatar">${avatarIcon}</div>
            <div class="message-content">
                <div class="message-header">
                    <span class="sender-name">${senderName}</span>
                    <span class="timestamp">${timestamp}</span>
                </div>
                <div class="message-text">
                    ${text === "<span class='streaming-cursor'></span>" ? text : parseMarkdown(text)}
                </div>
            </div>
        `;
        
        bubble.innerHTML = contentHtml;
        chatMessages.appendChild(bubble);
        scrollToBottom();
        
        // Render sources if passed immediately (fast-path compatibility)
        if (role === "assistant" && sources && sources.length > 0) {
            renderSources(bubble, sources);
        }
        
        return bubble;
    }"""

js_code = re.sub(r'function appendMessage\(role, text, sources = \[\]\) \{.*?\}(?=\s*// Append Error alert)', new_append_message, js_code, flags=re.DOTALL)


with open(os.path.join("static", "app.js"), "w", encoding="utf-8") as f:
    f.write(js_code)
print("app.js patched for streaming!")
