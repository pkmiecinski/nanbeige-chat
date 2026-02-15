"""Textual-based terminal UI for Nanbeige Chat — opencode-inspired design."""

from __future__ import annotations

import time
from pathlib import Path

from rich.markdown import Markdown
from rich.text import Text
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.reactive import reactive
from textual.widget import Widget
from textual.widgets import (
    Footer,
    Header,
    Input,
    Label,
    LoadingIndicator,
    RichLog,
    Static,
    TextArea,
)

from app.config import Settings
from app.conversation import Conversation
from app.model import ModelManager


# ── Custom Widgets ──────────────────────────────────────────────────────────


class ChatInput(TextArea):
    """TextArea that sends on Enter and inserts newline on Shift+Enter."""

    class Submitted(TextArea.Changed):
        """Posted when the user presses Enter to submit."""

        def __init__(self, text_area: TextArea, text: str) -> None:
            super().__init__(text_area)
            self.text = text

    async def _on_key(self, event) -> None:
        if event.key == "enter":
            event.stop()
            event.prevent_default()
            text = self.text.strip()
            if text:
                self.post_message(self.Submitted(self, text))
                self.clear()
            return
        await super()._on_key(event)


class StatusBar(Static):
    """Top status bar showing model info and stats."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._model_info = ""
        self._turn_count = 0

    def update_model_info(self, info: str) -> None:
        self._model_info = info
        self._refresh_display()

    def update_turns(self, count: int) -> None:
        self._turn_count = count
        self._refresh_display()

    def _refresh_display(self) -> None:
        self.update(
            f" [b]nanbeige[/b] │ {self._model_info} │ turns: {self._turn_count}"
        )


class MessageBubble(Static):
    """A single chat message with role-specific styling."""

    def __init__(self, role: str, content: str, thinking: str | None = None, **kwargs) -> None:
        self.role = role
        self.msg_content = content
        self.thinking_content = thinking
        super().__init__(**kwargs)

    def compose(self) -> ComposeResult:
        if self.role == "user":
            yield Static(
                f"[bold bright_cyan]  you[/]",
                classes="message-role",
            )
            yield Static(
                Markdown(self.msg_content),
                classes="message-body user-body",
            )
        else:
            yield Static(
                f"[bold bright_magenta]  nanbeige[/]",
                classes="message-role",
            )
            if self.thinking_content:
                yield Static(
                    f"[dim italic]💭 {self.thinking_content[:200]}{'...' if len(self.thinking_content) > 200 else ''}[/]",
                    classes="thinking-body",
                )
            yield Static(
                Markdown(self.msg_content),
                classes="message-body assistant-body",
            )


class StreamingMessage(Static):
    """A message that updates in real-time during streaming."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._chunks: list[str] = []
        self._is_complete = False

    def compose(self) -> ComposeResult:
        yield Static(
            "[bold bright_magenta]  nanbeige[/]",
            classes="message-role",
        )
        yield Static("▊", id="streaming-content", classes="message-body assistant-body")

    def append_chunk(self, chunk: str) -> None:
        self._chunks.append(chunk)
        full_text = "".join(self._chunks)
        try:
            content_widget = self.query_one("#streaming-content", Static)
            content_widget.update(Markdown(full_text + " ▊"))
        except NoMatches:
            pass

    def finalize(self) -> str:
        self._is_complete = True
        full_text = "".join(self._chunks)
        try:
            content_widget = self.query_one("#streaming-content", Static)
            content_widget.update(Markdown(full_text))
        except NoMatches:
            pass
        return full_text


class WelcomePanel(Static):
    """Welcome screen shown when no messages exist."""

    def compose(self) -> ComposeResult:
        yield Static(
            "\n\n"
            "[bold bright_magenta]     ╭──────────────────────────────────╮[/]\n"
            "[bold bright_magenta]     │[/]                                  [bold bright_magenta]│[/]\n"
            "[bold bright_magenta]     │[/]   [bold white]🔮  Nanbeige4.1-3B  Chat[/]        [bold bright_magenta]│[/]\n"
            "[bold bright_magenta]     │[/]                                  [bold bright_magenta]│[/]\n"
            "[bold bright_magenta]     ╰──────────────────────────────────╯[/]\n\n"
            "[dim]     Compact reasoning model with 3B parameters[/]\n"
            "[dim]     Supports deep thinking, code, math & tools[/]\n\n"
            "[dim italic]     Type a message below to start chatting...[/]\n"
            "[dim italic]     Press Ctrl+N for new chat, Ctrl+Q to quit[/]\n",
            id="welcome-text",
        )


# ── Main Application ───────────────────────────────────────────────────────


class NanbeigeChat(App):
    """Nanbeige Chat — terminal AI assistant."""

    TITLE = "nanbeige"
    SUB_TITLE = "chat"

    CSS = """
    Screen {
        background: $surface;
    }

    #status-bar {
        dock: top;
        height: 1;
        background: $primary-background;
        color: $text-muted;
        padding: 0 1;
    }

    #chat-container {
        height: 1fr;
        padding: 0 2;
        overflow-y: auto;
    }

    #welcome-panel {
        height: 1fr;
        content-align: center middle;
    }

    #welcome-text {
        text-align: center;
        width: 100%;
    }

    #input-area {
        dock: bottom;
        height: auto;
        max-height: 12;
        padding: 0 2;
        margin-bottom: 1;
    }

    #input-border {
        border: round $primary;
        height: auto;
        max-height: 10;
        padding: 0 1;
    }

    #input-border:focus-within {
        border: round $accent;
    }

    #user-input {
        height: auto;
        max-height: 8;
        min-height: 1;
        border: none;
        padding: 0;
    }

    #user-input:focus {
        border: none;
    }

    #input-hint {
        dock: bottom;
        height: 1;
        padding: 0 2;
        color: $text-muted;
        text-align: right;
    }

    .message-role {
        margin-top: 1;
        height: 1;
    }

    .message-body {
        margin: 0 0 0 4;
        padding: 0;
    }

    .user-body {
        color: $text;
    }

    .assistant-body {
        color: $text;
    }

    .thinking-body {
        margin: 0 0 0 4;
        color: $text-muted;
        height: auto;
    }

    MessageBubble {
        height: auto;
        margin: 0 0 1 0;
    }

    StreamingMessage {
        height: auto;
        margin: 0 0 1 0;
    }

    WelcomePanel {
        height: 1fr;
    }

    #loading-status {
        dock: bottom;
        height: 3;
        content-align: center middle;
        background: $surface;
    }

    LoadingIndicator {
        height: 1;
    }

    Footer {
        background: $primary-background;
    }
    """

    BINDINGS = [
        Binding("ctrl+q", "quit", "Quit", show=True),
        Binding("ctrl+n", "new_chat", "New Chat", show=True),
        Binding("ctrl+s", "save_chat", "Save", show=True),
        Binding("ctrl+t", "toggle_thinking", "Thinking", show=True),
        Binding("escape", "focus_input", "Focus Input", show=False),
    ]

    is_generating: reactive[bool] = reactive(False)
    show_thinking: reactive[bool] = reactive(True)

    def __init__(
        self,
        settings: Settings,
        model_manager: ModelManager,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.settings = settings
        self.model_manager = model_manager
        self.conversation = Conversation()
        self._streaming_widget: StreamingMessage | None = None

    def compose(self) -> ComposeResult:
        yield StatusBar(id="status-bar")
        yield VerticalScroll(
            WelcomePanel(id="welcome-panel"),
            id="chat-container",
        )
        with Vertical(id="input-area"):
            with Vertical(id="input-border"):
                yield ChatInput(id="user-input")
            yield Static(
                "[dim]Enter to send · Shift+Enter for newline · Ctrl+N new chat[/]",
                id="input-hint",
            )
        yield Footer()

    def on_mount(self) -> None:
        """Initialize the app after mounting."""
        input_area = self.query_one("#user-input", ChatInput)
        input_area.focus()
        input_area.show_line_numbers = False
        input_area.soft_wrap = True
        input_area.tab_behavior = "indent"

        # Update status bar
        status = self.query_one("#status-bar", StatusBar)
        info = self.model_manager.get_model_info()
        status.update_model_info(
            f"{info.get('parameters', '?')} · {info.get('device', '?')} · {info.get('dtype', '?')}"
        )
        status.update_turns(0)

    @on(ChatInput.Submitted)
    def on_chat_submitted(self, event: ChatInput.Submitted) -> None:
        """Handle Enter key submission from the chat input."""
        if self.is_generating:
            return
        self._send_message(event.text)

    def _send_message(self, text: str) -> None:
        """Add user message and trigger generation."""
        # Remove welcome panel if present
        try:
            welcome = self.query_one("#welcome-panel", WelcomePanel)
            welcome.remove()
        except NoMatches:
            pass

        # Add user message
        self.conversation.add_message("user", text)
        chat_container = self.query_one("#chat-container", VerticalScroll)
        chat_container.mount(MessageBubble("user", text))

        # Update status
        status = self.query_one("#status-bar", StatusBar)
        status.update_turns(self.conversation.turn_count)

        # Start generation
        self._generate_response()

    @work(thread=True)
    def _generate_response(self) -> None:
        """Generate model response in a background thread."""
        self.is_generating = True

        # Mount streaming widget
        streaming = StreamingMessage()
        self._streaming_widget = streaming
        chat_container = self.query_one("#chat-container", VerticalScroll)
        self.call_from_thread(chat_container.mount, streaming)

        try:
            messages = self.conversation.get_chat_messages(
                system_prompt=self.settings.system_prompt,
                max_turns=self.settings.max_history_turns,
            )

            for chunk in self.model_manager.generate_stream(messages):
                if self._streaming_widget is not None:
                    self.call_from_thread(self._streaming_widget.append_chunk, chunk)

            # Finalize
            if self._streaming_widget is not None:
                full_response = self.call_from_thread(self._streaming_widget.finalize)

                # Parse thinking
                thinking, answer = ModelManager.parse_thinking(full_response)
                self.conversation.add_message(
                    "assistant", answer, thinking=thinking
                )

        except Exception as e:
            error_msg = f"**Error:** {e}"
            if self._streaming_widget is not None:
                self.call_from_thread(self._streaming_widget.append_chunk, error_msg)
                self.call_from_thread(self._streaming_widget.finalize)

        finally:
            self.is_generating = False
            self._streaming_widget = None
            # Scroll to bottom
            self.call_from_thread(self._scroll_to_bottom)

    def _scroll_to_bottom(self) -> None:
        """Scroll chat container to the bottom."""
        chat_container = self.query_one("#chat-container", VerticalScroll)
        chat_container.scroll_end(animate=False)

    async def action_new_chat(self) -> None:
        """Start a new chat session."""
        if self.is_generating:
            return

        self.conversation = Conversation()
        chat_container = self.query_one("#chat-container", VerticalScroll)
        await chat_container.remove_children()
        await chat_container.mount(WelcomePanel(id="welcome-panel"))

        status = self.query_one("#status-bar", StatusBar)
        status.update_turns(0)

        self.query_one("#user-input", ChatInput).focus()

    def action_save_chat(self) -> None:
        """Save the current chat to disk."""
        if not self.conversation.messages:
            self.notify("Nothing to save", severity="warning")
            return

        save_dir = Path.home() / ".nanbeige" / "chats"
        save_dir.mkdir(parents=True, exist_ok=True)
        filename = f"chat_{int(time.time())}.json"
        save_path = save_dir / filename
        self.conversation.save(save_path)
        self.notify(f"Chat saved to {save_path}", severity="information")

    def action_toggle_thinking(self) -> None:
        """Toggle display of thinking/reasoning content."""
        self.show_thinking = not self.show_thinking
        state = "shown" if self.show_thinking else "hidden"
        self.notify(f"Thinking content: {state}", severity="information")

    def action_focus_input(self) -> None:
        """Focus the input area."""
        self.query_one("#user-input", ChatInput).focus()
