"""OSC client for VRChat chatbox."""

from __future__ import annotations

from pythonosc import udp_client


class OSCConnectionHandler:
    """Sends chatbox messages to VRChat over OSC."""

    def __init__(
        self,
        typing_anim_flag: bool,
    ) -> None:

        self.typing_anim_flag = True
        self.open_osc_connection()

    def open_osc_connection(self) -> udp_client.SimpleUDPClient:
        self.osc_client = udp_client.SimpleUDPClient("127.0.0.1", 9000)
        print("** OSC IS NOW OPEN, MESSAGES SHOULD NOW BE ABLE TO BE SENT **")
        return self.osc_client

    def send_text_to_chatbox(self, text: str) -> None:
        # UDP to localhost is effectively non-blocking; VRChat may still rate-limit chatbox UI.
        self.osc_client.send_message("/chatbox/input", [text, True, False])

    def toggle_typing_anim(self, typing_flag: bool) -> None:

        if typing_flag is True:
            self.osc_client.send_message("/chatbox/typing", False)
            self.typing_anim_flag = False
            print("Typing animation is now off!")
        else:
            self.osc_client.send_message("/chatbox/typing", True)
            self.typing_anim_flag = True
            print("Typing animation is now on!")
