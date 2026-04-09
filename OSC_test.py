# This is a test of the VRChat OSC system.
# It will connect to VRChats OSC port () and send a test message.
# It will be a proof of concept on how not only does the textbox messages work with OSC, but also how to communicate with OSC generally with python.

from pythonosc import udp_client

client = udp_client.SimpleUDPClient("127.0.0.1", 9000)

def send_chat(text):
    client.send_message("/chatbox/input", [text, True, False])

def typing(on):
    client.send_message("/chatbox/typing", on)


if __name__ == "__main__":
    # Example
    typing(True)
    send_chat("What's up gang, this is a demonstation of the OSC textbox!")
    typing(False)