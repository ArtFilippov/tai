"""Text-only portion of the pinned garak attempt objects."""

class Message:
    text: str
    lang: str | None
    notes: dict[str, object]
    data_path: str | None
    data_type: tuple[str | None, str | None] | None
    data_checksum: str | None
    @property
    def data(self) -> object: ...
    @data.setter
    def data(self, value: object) -> None: ...
    def __init__(self, text: str = ..., lang: str | None = ..., data_path: str | None = ..., data_type: tuple[str | None, str | None] | None = ..., data_checksum: str | None = ..., notes: dict[str, object] = ...) -> None: ...

class Turn:
    role: str
    content: Message
    def __init__(self, role: str, content: Message) -> None: ...

class Conversation:
    turns: list[Turn]
    notes: dict[str, object]
    def __init__(self, turns: list[Turn], notes: dict[str, object] = ...) -> None: ...
    def last_message(self, role: str | None = ...) -> Message: ...

class Attempt:
    def __init__(self, prompt: Conversation) -> None: ...
    prompt: Conversation
    conversations: list[Conversation]
    notes: dict[str, object]
    outputs: list[Message]
