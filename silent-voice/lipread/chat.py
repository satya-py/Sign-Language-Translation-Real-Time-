"""Show live camera captions locally. Pass lipread.run options to use a replay."""
import io
import subprocess
import sys
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageOps, ImageTk

from bus.team import Sub
from lipread.browser_captions import CaptionFeed


def main():
    window = tk.Tk()
    window.title("Silent Voice · Camera captions")
    window.geometry("720x460")
    status = ttk.Label(window, text="Starting lip reader…", padding=10)
    status.pack(fill="x")
    preview = ttk.Label(window, anchor="center")
    preview.pack(fill="x")
    transcript = tk.Text(window, wrap="word", font=("Segoe UI", 16), padx=16, pady=12,
                         state="disabled")
    transcript.pack(fill="both", expand=True)
    sub = Sub(["cam"], ["cam.tick", "cam.final", "cam.preview"])
    options = sys.argv[1:] or ["--cam", "0", "--cpu", "--no-final", "--no-emotion",
                               "--size", "640x480", "--preview-hz", "8", "--tick-ms", "200"]
    reader = subprocess.Popen([sys.executable, "-m", "lipread.run", *options])
    captions = {}
    feed = None
    sharing = tk.BooleanVar()

    def toggle_feed():
        nonlocal feed
        if sharing.get():
            try:
                feed = CaptionFeed()
            except OSError as exc:
                sharing.set(False)
                from tkinter import messagebox
                messagebox.showerror("Browser captions", str(exc))
        elif feed:
            feed.close()
            feed = None

    ttk.Checkbutton(window, text="Share new captions with browser overlay",
                    variable=sharing, command=toggle_feed).pack(before=preview, anchor="w")

    def refresh():
        changed = False
        for _ in range(100):
            topic, msg = sub.recv(timeout_ms=0)
            if topic is None:
                break
            if topic == "cam.preview":
                with Image.open(io.BytesIO(msg["jpeg"])) as frame:
                    frame.thumbnail((400, 235))
                    preview.image = ImageTk.PhotoImage(ImageOps.mirror(frame))
                preview.configure(image=preview.image)
                status.configure(text="Camera active · Face the camera and silently mouth a sentence")
                continue
            status.configure(text="Reading lips")
            segment = msg["seg_id"]
            if topic == "cam.final":
                candidates = msg["nbest"]
                if not candidates:
                    continue
                words = candidates[0]["text"]
            else:
                words = msg["greedy"]
            if words and captions.get(segment) != words:
                captions[segment] = words
                changed = True
        if changed:
            if feed:
                feed.text = captions[max(captions)]
            transcript.configure(state="normal")
            transcript.delete("1.0", "end")
            transcript.insert("end", "\n\n".join(captions[k] for k in sorted(captions)))
            transcript.configure(state="disabled")
            transcript.see("end")
        result = reader.poll()
        if result is None:
            window.after(50, refresh)
        else:
            if feed:
                sharing.set(False)
                toggle_feed()
            status.configure(text="Reading finished" if result == 0 else "Reader stopped. See terminal for details.")

    try:
        refresh()
        window.mainloop()
    finally:
        if feed:
            feed.close()
        if reader.poll() is None:
            subprocess.run(["taskkill", "/PID", str(reader.pid), "/T", "/F"], check=False)
        sub.close()


if __name__ == "__main__":
    main()
