"""
src/ui/app.py
-------------
Gradio customer support portal UI.

This UI is primarily for:
1. Internal demo / QA testing
2. Customer self-service portal (embedded in a larger website)
3. Agent-assist mode — agents paste customer queries, see AI answers

Design: Conversational interface that preserves session context across
messages, shows agent routing attribution, and highlights escalations.
"""

from __future__ import annotations

import os
import uuid

import gradio as gr
import httpx

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
API_TOKEN    = os.getenv("API_TOKEN",    "dev-token")

_http = httpx.Client(timeout=60.0)

# Fixed session and customer ID for demo; in production, inject from auth context
_SESSION_ID  = str(uuid.uuid4())
_CUSTOMER_ID = os.getenv("DEMO_CUSTOMER_ID", "CUST-000001")


def chat(
    user_message: str,
    history: list,
    customer_id: str,
) -> tuple[list, str]:
    """Send message to the SupportIQ API and append to chat history."""
    if not user_message.strip():
        return history, ""

    try:
        resp = _http.post(
            f"{API_BASE_URL}/api/v1/support/query",
            headers={
                "Authorization":  f"Bearer {API_TOKEN}",
                "X-Customer-ID":  customer_id or _CUSTOMER_ID,
                "X-Channel":      "web",
            },
            json={
                "customer_id": customer_id or _CUSTOMER_ID,
                "session_id":  _SESSION_ID,
                "query":       user_message,
                "channel":     "web",
            },
        )
        resp.raise_for_status()
        data = resp.json()

        agent      = data.get("agent_used", "unknown")
        confidence = data.get("confidence", 0.0)
        escalated  = data.get("requires_escalation", False)
        answer     = data.get("answer", "No answer returned.")
        citations  = data.get("citations", [])

        # Build a rich response with metadata
        meta_lines = [f"🤖 Agent: **{agent.upper()}** | Confidence: {confidence:.0%}"]
        if escalated:
            meta_lines.append("⚠️ **Escalated to human agent**")
        if citations:
            meta_lines.append("📄 Sources: " + " · ".join(citations[:3]))

        full_response = answer + "\n\n" + "\n".join(meta_lines)

    except httpx.TimeoutException:
        full_response = "⏱️ The system is taking longer than expected. Please try again."
    except httpx.HTTPStatusError as exc:
        full_response = f"❌ API error {exc.response.status_code}. Please try again."
    except Exception as exc:
        full_response = f"❌ Connection error: {exc}"

    history.append((user_message, full_response))
    return history, ""


def build_ui() -> gr.Blocks:
    with gr.Blocks(
        title="SupportIQ — AI Customer Support",
        theme=gr.themes.Soft(primary_hue="blue"),
    ) as demo:
        gr.Markdown("""
# 🎯 SupportIQ — AI Customer Support Portal
**Powered by Adaptive RAG · SQL · Document Search · Live Web**
_Ask about your orders, return policies, product specs, or current promotions._
""")

        with gr.Row():
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(
                    label="Support Conversation",
                    height=500,
                    show_copy_button=True,
                )
                with gr.Row():
                    msg = gr.Textbox(
                        placeholder="Type your question here...",
                        label="Your message",
                        scale=4,
                        lines=2,
                    )
                    send_btn = gr.Button("Send →", variant="primary", scale=1)

            with gr.Column(scale=1):
                gr.Markdown("### Session Info")
                customer_input = gr.Textbox(
                    label="Customer ID",
                    value=_CUSTOMER_ID,
                    info="Your account ID for order lookups",
                )
                gr.Markdown("""
---
### How it works
| Your question | Route |
|--------------|-------|
| Order status | 🗄️ SQL Agent |
| Return policy | 📄 RAG Agent |
| Product specs | 📄 RAG Agent |
| Current sales | 🌐 Web Agent |
| Complex issues | 👤 Human |

---
### Example questions
- *"Where is my order ORD-2026-001234?"*
- *"What is your return window?"*
- *"Is the XR-500 compatible with iPhone?"*
- *"Any promotions today?"*
""")
                clear_btn = gr.Button("🗑️ Clear Chat", variant="secondary")

        history_state = gr.State([])

        send_btn.click(
            fn=chat,
            inputs=[msg, history_state, customer_input],
            outputs=[chatbot, msg],
        )
        msg.submit(
            fn=chat,
            inputs=[msg, history_state, customer_input],
            outputs=[chatbot, msg],
        )
        clear_btn.click(lambda: ([], []), outputs=[chatbot, history_state])

    return demo


if __name__ == "__main__":
    build_ui().launch(server_name="0.0.0.0", server_port=7860, share=False)
