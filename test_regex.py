import re

text1 = "Your appointment is confirmed. [BOOK_APPOINTMENT]"
text2 = "Let me check. [Pause] Okay, done."
text3 = "This is a [test] of the [emergency] system."

for text in [text1, text2, text3]:
    print(f"Original: {text}")
    clean = re.sub(r'\[.*?\]', '', text).strip()
    print(f"Cleaned : {clean}")
