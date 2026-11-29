import tkinter as tk
from tkinter import scrolledtext
import chatbot as bot


class ChatbotGUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Smart AI Chatbot")
        self.root.geometry("620x500")

        self.logger = bot.SessionLogger()

        # Chat history area
        self.chat_area = scrolledtext.ScrolledText(
            root, wrap=tk.WORD, state=tk.DISABLED, font=("Segoe UI", 10)
        )
        self.chat_area.pack(padx=12, pady=(12, 6), fill=tk.BOTH, expand=True)

        # Bottom controls frame
        bottom_frame = tk.Frame(root)
        bottom_frame.pack(padx=12, pady=(0, 12), fill=tk.X)

        self.entry = tk.Entry(bottom_frame, font=("Segoe UI", 11))
        self.entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8))
        self.entry.bind("<Return>", self.send_message)

        send_btn = tk.Button(bottom_frame, text="Send", width=10, command=self.send_message)
        send_btn.pack(side=tk.LEFT, padx=(0, 6))

        reset_btn = tk.Button(bottom_frame, text="Reset Context", width=12, command=self.reset_context)
        reset_btn.pack(side=tk.LEFT)

        self._append_text("Chatbot", "Hello! Ask a question or type 'Reset Context' to clear memory.\n")

    def _append_text(self, sender: str, text: str) -> None:
        self.chat_area.config(state=tk.NORMAL)
        self.chat_area.insert(tk.END, f"{sender}: {text}\n")
        self.chat_area.config(state=tk.DISABLED)
        self.chat_area.see(tk.END)

    def reset_context(self) -> None:
        bot.conversation_context = {
            "previous_intent": None,
            "previous_user_message": None,
            "previous_bot_response": None,
        }
        msg = "Conversation context cleared!"
        self._append_text("Chatbot", f"{msg}\n")
        self.logger.record("reset", "system_reset", 1.0, msg, False)

    def send_message(self, event=None) -> None:
        user_msg = self.entry.get().strip()
        if not user_msg:
            return
        self.entry.delete(0, tk.END)

        self._append_text("You", user_msg)

        prev_intent = bot.conversation_context.get("previous_intent")
        is_ctx = bot.is_followup(user_msg) and bool(prev_intent)

        reply, logged_intent, conf_score, _ = bot.get_response(user_msg)

        if is_ctx:
            meta = f"[Context Intent: {prev_intent} | Confidence: {conf_score:.3f}]"
        elif logged_intent == "fallback":
            meta = f"[Intent: fallback | Confidence: {conf_score:.3f}]"
        else:
            meta = f"[Predicted Intent: {logged_intent} | Confidence: {conf_score:.3f}]"

        self._append_text("Chatbot", f"{reply}\n{meta}\n")
        self.logger.record(user_msg, logged_intent, conf_score, reply, is_ctx)


if __name__ == "__main__":
    root = tk.Tk()
    app = ChatbotGUI(root)
    root.mainloop()