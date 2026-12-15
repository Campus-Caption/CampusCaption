"""Windows-only caption display. Keep Tk and its event loop out of the web server."""
import asyncio
import multiprocessing
from contextlib import asynccontextmanager
from multiprocessing.connection import Connection


@asynccontextmanager
async def caption_window():
    reader, writer = multiprocessing.Pipe(duplex=False)
    with reader, writer:
        window = multiprocessing.Process(target=show_captions, args=(reader,), daemon=True)
        window.start()
        reader.close()
        try:
            yield window, writer
        finally:
            writer.close()  # EOF also closes the window if the server exits unexpectedly.
            await asyncio.to_thread(window.join, 1)
            if window.is_alive():
                window.terminate()
                await asyncio.to_thread(window.join)
            window.close()


def show_captions(pipe: Connection) -> None:
    import tkinter as tk
    from tkinter.font import Font

    root = tk.Tk()
    root.title("CampusCaption")
    root.configure(background="white")
    root.attributes("-topmost", True, "-toolwindow", True, "-transparentcolor", "white")
    width = min(900, root.winfo_screenwidth() - 40)
    x = (root.winfo_screenwidth() - width) // 2
    y = max(0, root.winfo_screenheight() - 360)
    root.geometry(f"{width}x260+{x}+{y}")
    root.minsize(200, 80)
    root.bind("<Escape>", lambda event: root.destroy())

    # Keep the native title bar for dragging, resizing and closing even when the text is hidden.
    font = Font(family="Segoe UI", size=-40)
    captions = tk.Canvas(root, background="white", borderwidth=0, highlightthickness=0)
    captions.place(relx=.05, rely=.96, relwidth=.9, anchor="sw")
    label = captions.create_text(0, 0, anchor="sw", fill="black", font=font)

    def resize(event):
        captions.coords(label, 1, event.height)
        captions.itemconfigure(label, width=event.width - 2)

    captions.bind("<Configure>", resize)

    def refresh():
        try:
            frame = None
            while pipe.poll():
                frame = pipe.recv()
        except (EOFError, OSError):
            root.destroy()
            return
        if frame is not None:
            text, size, lines = frame
            font.configure(size=-size)  # Negative sizes use pixels, like the overlay.
            captions.configure(height=font.metrics("linespace") * lines)
            captions.itemconfigure(label, text=text)
        root.after(33, refresh)

    refresh()
    root.mainloop()
