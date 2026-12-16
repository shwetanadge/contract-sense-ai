"""
Session-state transitions for the Streamlit app.

The bug this fixes: the old demo kept showing the previous document's
answer after the user switched to a different document, because the chat
history was never cleared. Every transition between source documents --
built-in regulations to an upload, upload to built-in, or one uploaded
file to another -- must wipe the chat history, so an answer is never
shown against the wrong document.

Kept as a pure function (it only touches a dict-like state object) so it
can be unit-tested without Streamlit.
"""


def clear_chat_on_source_switch(state, new_source):
    """
    Record a switch to `new_source` in `state` (a dict-like such as
    st.session_state). If the source actually changed, clear the chat
    history and return True; otherwise return False.
    """
    if state.get("active_source") != new_source:
        state["active_source"] = new_source
        state["messages"] = []
        return True
    return False
